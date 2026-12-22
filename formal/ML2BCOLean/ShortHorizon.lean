module

public import ML2BCOLean.LowerBounds
public import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
public import Mathlib.MeasureTheory.Measure.Haar.NormedSpace
public import Mathlib.MeasureTheory.Group.Integral
public import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
public import Mathlib.Analysis.Calculus.ParametricIntegral
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Short-Horizon Upper Bound via Law-Matched Smoothing (Theorem 3)

This module proves Section 4 of `main.tex`:
- Exact radial moments on the Euclidean unit ball via `Measure.addHaar_ball_of_pos`, giving
  the quadratic-vanishing ball kernel `k(u) = c_d (1 - ‖u‖^2)_+^2` and exact score second moment
  `V = E[‖4 U / (1 - ‖U‖^2)‖^2] = 2 d (d + 4) ≤ 10 d^2` (Eq. (34) / `eq:moment`).
- Exact differentiation under the integral sign (`ballSmooth_supporting_ineq`) giving
  `E[g_t] = ∇ F_t(x_t)` and the convex supporting inequality even at boundary points `‖x_t‖ = 1`.
- One-point projected OGD policy (`ogdPolicy`) achieving **Theorem 3** (`thm_short`,
  `thm_short_d3_order`, `thm_short_d3_little_o`):
  `A_d(T) ≤ min {T, 4 √d T^{3/4}}` for all `d, T ≥ 1`, and consequently
  `A_d(d^3) = Θ(d^{11/4}) = o(d^{3/2} √(d^3))` as `d → ∞` (both unrestricted and restricted).
- Scalar-oracle `StepPolicy` variant (`ogdStepPolicy`, `expectedPseudoRegret_ogdStepPolicy_le`)
  used directly for the `G > d^{-1/6}` regime of Lemma 11 in Theorem 4.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped BigOperators ENNReal NNReal

namespace ML2BCO

section BallKernel

variable {d : ℕ}

/-- Exact radial power moment on the open unit ball `Metric.ball 0 1 ⊆ ℝ^d` via layer-cake
and `Measure.addHaar_ball_of_pos`:
`∫ x in ball 0 1, ‖x‖^n ∂volume = (volume (ball 0 1)).toReal * (d / (d + n))`. -/
lemma ball_integral_norm_pow (hd : 1 ≤ d) {n : ℕ} (hn : 1 ≤ n) :
    ∫ x in Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1, ‖x‖ ^ n ∂volume =
      (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal *
        ((d : ℝ) / ((d : ℝ) + (n : ℝ))) := by
  let vol : Measure (EuclideanSpace ℝ (Fin d)) := volume
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
  have hB_meas : MeasurableSet B := Metric.isOpen_ball.measurableSet
  have hB_lt_top : vol B < ⊤ := measure_ball_lt_top
  have hB_fin : IsFiniteMeasure (vol.restrict B) := ⟨by simp [hB_lt_top]⟩
  have hI_fin : IsFiniteMeasure ((volume : Measure ℝ).restrict (Ioc (0 : ℝ) 1)) :=
    ⟨by simp [Real.volume_Ioc]⟩
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  -- Layer-cake identity on `B`: `‖x‖^n = ∫ t in Ioc 0 1, (if t ≤ ‖x‖^n then 1 else 0)`.
  have hlayer : ∀ x ∈ B, ‖x‖ ^ n =
      ∫ t in Ioc (0 : ℝ) 1, (if t ≤ ‖x‖ ^ n then (1 : ℝ) else 0) ∂volume := by
    intro x hx
    have hnorm : ‖x‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hx
    have hpow_le : ‖x‖ ^ n ≤ 1 := pow_le_one₀ (norm_nonneg x) hnorm.le
    have hset : Ioc (0 : ℝ) 1 ∩ {t : ℝ | t ≤ ‖x‖ ^ n} = Ioc (0 : ℝ) (‖x‖ ^ n) := by
      ext t
      simp only [mem_inter_iff, mem_Ioc, mem_ofPred_eq]
      constructor
      · rintro ⟨⟨ht0, _⟩, htle⟩; exact ⟨ht0, htle⟩
      · rintro ⟨ht0, htle⟩; exact ⟨⟨ht0, le_trans htle hpow_le⟩, htle⟩
    have hmeas : MeasurableSet {t : ℝ | t ≤ ‖x‖ ^ n} := measurableSet_Iic
    have h1 : (∫ t in Ioc (0 : ℝ) 1, (if t ≤ ‖x‖ ^ n then (1 : ℝ) else 0) ∂volume) =
        ∫ t in Ioc (0 : ℝ) 1, Set.indicator {t : ℝ | t ≤ ‖x‖ ^ n} (fun _ => (1 : ℝ)) t ∂volume := by
      refine setIntegral_congr_fun measurableSet_Ioc fun t _ => ?_
      simp [Set.indicator]
    rw [h1, setIntegral_indicator hmeas, hset, setIntegral_const, smul_eq_mul, mul_one,
      Measure.real_def, Real.volume_Ioc, sub_zero, ENNReal.toReal_ofReal (pow_nonneg (norm_nonneg x) n)]
  have heq1 : ∫ x in B, ‖x‖ ^ n ∂vol =
      ∫ x in B, (∫ t in Ioc (0 : ℝ) 1, (if t ≤ ‖x‖ ^ n then (1 : ℝ) else 0) ∂volume) ∂vol :=
    setIntegral_congr_fun hB_meas hlayer
  -- Joint integrability for Fubini swap.
  have hjoint_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
      if p.2 ≤ ‖p.1‖ ^ n then (1 : ℝ) else 0)
      ((vol.restrict B).prod ((volume : Measure ℝ).restrict (Ioc (0 : ℝ) 1))) := by
    have hset : MeasurableSet {p : EuclideanSpace ℝ (Fin d) × ℝ | p.2 ≤ ‖p.1‖ ^ n} :=
      measurableSet_le measurable_snd (measurable_fst.norm.pow_const n)
    refine Integrable.of_bound (Measurable.ite hset measurable_const measurable_const).aestronglyMeasurable 1 ?_
    filter_upwards with p
    split_ifs <;> norm_num
  rw [heq1, MeasureTheory.integral_integral_swap hjoint_int]
  -- Evaluate the inner `x`-integral for each `t ∈ Ioc 0 1` using `Measure.addHaar_ball_of_pos`.
  have hinner : ∀ t ∈ Ioc (0 : ℝ) 1,
      (∫ x in B, (if t ≤ ‖x‖ ^ n then (1 : ℝ) else 0) ∂vol) =
        (vol B).toReal * (1 - t ^ ((d : ℝ) / (n : ℝ))) := by
    intro t ht
    set r : ℝ := t ^ ((n : ℝ)⁻¹)
    have hr_pos : 0 < r := Real.rpow_pos_of_pos ht.1 _
    have hr_le1 : r ≤ 1 := Real.rpow_le_one ht.1.le ht.2 (by positivity)
    have hr_pow : r ^ n = t := by
      dsimp [r]
      rw [← Real.rpow_natCast, ← Real.rpow_mul ht.1.le, inv_mul_cancel₀ hn_pos.ne', Real.rpow_one]
    have hset_eq : B ∩ {x : EuclideanSpace ℝ (Fin d) | t ≤ ‖x‖ ^ n} = B \ Metric.ball 0 r := by
      ext x
      simp only [mem_inter_iff, mem_ofPred_eq, Set.mem_sdiff, Metric.mem_ball, dist_zero_right]
      constructor
      · rintro ⟨hxB, hle⟩
        refine ⟨hxB, fun hlt => ?_⟩
        have hpow_lt : ‖x‖ ^ n < r ^ n := pow_lt_pow_left₀ hlt (norm_nonneg x) (by omega)
        linarith
      · rintro ⟨hxB, hnlt⟩
        refine ⟨hxB, ?_⟩
        have hge : r ≤ ‖x‖ := le_of_not_gt hnlt
        have hpow_le : r ^ n ≤ ‖x‖ ^ n := pow_le_pow_left₀ hr_pos.le hge n
        linarith
    have hsub : Metric.ball (0 : EuclideanSpace ℝ (Fin d)) r ⊆ B := Metric.ball_subset_ball hr_le1
    have hmeas_x : MeasurableSet {x : EuclideanSpace ℝ (Fin d) | t ≤ ‖x‖ ^ n} :=
      measurableSet_le measurable_const (continuous_norm.pow n).measurable
    have h1 : (∫ x in B, (if t ≤ ‖x‖ ^ n then (1 : ℝ) else 0) ∂vol) =
        ∫ x in B, Set.indicator {x : EuclideanSpace ℝ (Fin d) | t ≤ ‖x‖ ^ n} (fun _ => (1 : ℝ)) x ∂vol := by
      refine setIntegral_congr_fun hB_meas fun x _ => ?_
      simp [Set.indicator]
    rw [h1, setIntegral_indicator hmeas_x, hset_eq, setIntegral_const, smul_eq_mul, mul_one,
      Measure.real_def, measure_sdiff hsub Metric.isOpen_ball.nullMeasurableSet
        (ne_of_lt (lt_of_le_of_lt (measure_mono hsub) hB_lt_top))]
    have hball_r : vol (Metric.ball 0 r) = ENNReal.ofReal (r ^ d) * vol B := by
      have h := Measure.addHaar_ball_of_pos vol (0 : EuclideanSpace ℝ (Fin d)) hr_pos
      simpa [finrank_euclideanSpace_fin, B] using h
    have hr_d : r ^ d = t ^ ((d : ℝ) / (n : ℝ)) := by
      dsimp [r]
      rw [← Real.rpow_natCast, ← Real.rpow_mul ht.1.le, div_eq_inv_mul]
    rw [hball_r, hr_d, ENNReal.toReal_sub_of_le
      (by
        calc ENNReal.ofReal (t ^ ((d : ℝ) / (n : ℝ))) * vol B
            ≤ 1 * vol B := by
              gcongr
              exact ENNReal.ofReal_le_one.mpr (Real.rpow_le_one ht.1.le ht.2 (by positivity))
          _ = vol B := one_mul _) hB_lt_top.ne,
      ENNReal.toReal_mul, ENNReal.toReal_ofReal (Real.rpow_nonneg ht.1.le _)]
    ring
  rw [setIntegral_congr_fun measurableSet_Ioc hinner, integral_const_mul,
    ← intervalIntegral.integral_of_le zero_le_one]
  congr 1
  have hint_rpow : IntervalIntegrable (fun t : ℝ => t ^ ((d : ℝ) / (n : ℝ))) volume 0 1 :=
    intervalIntegral.intervalIntegrable_rpow' (by linarith [div_pos hd_pos hn_pos])
  rw [intervalIntegral.integral_sub intervalIntegrable_const hint_rpow,
    intervalIntegral.integral_const, smul_eq_mul, sub_zero, one_mul,
    integral_rpow (Or.inl (by linarith [div_pos hd_pos hn_pos]))]
  have hpos_exp : (0 : ℝ) < (d : ℝ) / (n : ℝ) + 1 := by positivity
  rw [Real.one_rpow, Real.zero_rpow hpos_exp.ne', sub_zero]
  field_simp [hn_pos.ne', (show (d : ℝ) + (n : ℝ) ≠ 0 by positivity)]
  ring

/-- Unnormalized quadratic-vanishing radial kernel `(1 - ‖u‖^2)_+^2` on `ℝ^d`. -/
noncomputable def ballKernelRaw (u : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (max 0 (1 - ‖u‖ ^ 2)) ^ 2

lemma ballKernelRaw_nonneg (u : EuclideanSpace ℝ (Fin d)) : 0 ≤ ballKernelRaw u :=
  sq_nonneg _

lemma continuous_ballKernelRaw : Continuous (ballKernelRaw (d := d)) :=
  (continuous_const.max (continuous_const.sub (continuous_norm.pow 2))).pow 2

lemma ballKernelRaw_eq_zero_of_ge {u : EuclideanSpace ℝ (Fin d)} (hu : 1 ≤ ‖u‖) :
    ballKernelRaw u = 0 := by
  unfold ballKernelRaw
  have h1 : 1 - ‖u‖ ^ 2 ≤ 0 := by nlinarith [norm_nonneg u]
  rw [max_eq_left h1, zero_pow (by norm_num)]

lemma ballKernelRaw_eq_of_lt {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ < 1) :
    ballKernelRaw u = (1 - ‖u‖ ^ 2) ^ 2 := by
  unfold ballKernelRaw
  have h1 : 0 ≤ 1 - ‖u‖ ^ 2 := by nlinarith [norm_nonneg u]
  rw [max_eq_right h1]

lemma integrable_ballKernelRaw : Integrable (ballKernelRaw (d := d)) volume := by
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
  have hB_lt_top : volume B < ⊤ := measure_ball_lt_top
  refine Integrable.mono' (integrable_indicator_iff Metric.isOpen_ball.measurableSet |>.mpr
    (integrableOn_const (C := (1 : ℝ)) hB_lt_top.ne)) continuous_ballKernelRaw.aestronglyMeasurable ?_
  filter_upwards with u
  rw [Real.norm_eq_abs, abs_of_nonneg (ballKernelRaw_nonneg u)]
  by_cases hu : u ∈ B
  · rw [Set.indicator_of_mem hu]
    have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [ballKernelRaw_eq_of_lt hlt]
    have h1 : 0 ≤ 1 - ‖u‖ ^ 2 := by nlinarith [norm_nonneg u]
    have h2 : 1 - ‖u‖ ^ 2 ≤ 1 := by nlinarith [sq_nonneg ‖u‖]
    nlinarith
  · rw [Set.indicator_of_notMem hu]
    have hge : 1 ≤ ‖u‖ := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [ballKernelRaw_eq_zero_of_ge hge]

/-- Exact integral of `ballKernelRaw` on `ℝ^d`:
`∫ u, (1 - ‖u‖^2)_+^2 = vol(B) * 8 / ((d + 2)(d + 4))`. -/
lemma integral_ballKernelRaw (hd : 1 ≤ d) :
    ∫ u : EuclideanSpace ℝ (Fin d), ballKernelRaw u ∂volume =
      (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal *
        (8 / (((d : ℝ) + 2) * ((d : ℝ) + 4))) := by
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
  have hB_meas : MeasurableSet B := Metric.isOpen_ball.measurableSet
  have hB_lt_top : volume B < ⊤ := measure_ball_lt_top
  have hsupp : ∫ u : EuclideanSpace ℝ (Fin d), ballKernelRaw u ∂volume = ∫ u in B, ballKernelRaw u ∂volume := by
    rw [← integral_indicator hB_meas]
    congr 1
    ext u
    by_cases hu : u ∈ B
    · simp [hu]
    · have hge : 1 ≤ ‖u‖ := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
      simp [hu, ballKernelRaw_eq_zero_of_ge hge]
  rw [hsupp]
  have hpoly : ∀ u ∈ B, ballKernelRaw u = 1 - 2 * ‖u‖ ^ 2 + ‖u‖ ^ 4 := by
    intro u hu
    have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [ballKernelRaw_eq_of_lt hlt]; ring
  rw [setIntegral_congr_fun hB_meas hpoly]
  have hint1 : IntegrableOn (fun _ : EuclideanSpace ℝ (Fin d) => (1 : ℝ)) B volume :=
    integrableOn_const hB_lt_top.ne
  have hint2 : IntegrableOn (fun u : EuclideanSpace ℝ (Fin d) => 2 * ‖u‖ ^ 2) B volume := by
    refine Integrable.mono' (integrableOn_const hB_lt_top.ne (C := (2 : ℝ)))
      (continuous_const.mul (continuous_norm.pow 2)).aestronglyMeasurable ?_
    filter_upwards [ae_restrict_mem hB_meas] with u hu
    have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    nlinarith [norm_nonneg u]
  have hint4 : IntegrableOn (fun u : EuclideanSpace ℝ (Fin d) => ‖u‖ ^ 4) B volume := by
    refine Integrable.mono' (integrableOn_const hB_lt_top.ne (C := (1 : ℝ)))
      (continuous_norm.pow 4).aestronglyMeasurable ?_
    filter_upwards [ae_restrict_mem hB_meas] with u hu
    have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have h1 : ‖u‖ ^ 4 ≤ 1 ^ 4 := pow_le_pow_left₀ (norm_nonneg u) hlt.le 4
    linarith
  have h12 : IntegrableOn (fun x : EuclideanSpace ℝ (Fin d) => 1 - 2 * ‖x‖ ^ 2) B volume :=
    hint1.sub hint2
  rw [integral_add h12 hint4, integral_sub hint1 hint2, integral_const_mul,
    setIntegral_const, smul_eq_mul, mul_one, Measure.real_def,
    ball_integral_norm_pow hd (n := 2) (by omega),
    ball_integral_norm_pow hd (n := 4) (by omega)]
  have hd2 : (d : ℝ) + 2 ≠ 0 := by positivity
  have hd4 : (d : ℝ) + 4 ≠ 0 := by positivity
  push_cast
  field_simp [hd2, hd4]
  ring

lemma integral_ballKernelRaw_pos (hd : 1 ≤ d) :
    0 < ∫ u : EuclideanSpace ℝ (Fin d), ballKernelRaw u ∂volume := by
  rw [integral_ballKernelRaw hd]
  have hB_pos : 0 < volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
    Metric.isOpen_ball.measure_pos volume (Metric.nonempty_ball.mpr zero_lt_one)
  have hB_lt_top : volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) < ⊤ :=
    measure_ball_lt_top
  have hreal_pos : 0 < (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal :=
    ENNReal.toReal_pos hB_pos.ne' hB_lt_top.ne
  positivity

/-- Normalization constant `c_d = (∫ (1 - ‖u‖^2)_+^2)^{-1}`. -/
noncomputable def ballKernelConst (d : ℕ) : ℝ :=
  (∫ u : EuclideanSpace ℝ (Fin d), ballKernelRaw u ∂volume)⁻¹

/-- Normalized quadratic-vanishing kernel density `k(u) = c_d (1 - ‖u‖^2)_+^2`. -/
noncomputable def ballKernel (u : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ballKernelConst d * ballKernelRaw u

lemma ballKernelConst_pos (hd : 1 ≤ d) : 0 < ballKernelConst d :=
  inv_pos.mpr (integral_ballKernelRaw_pos hd)

lemma ballKernel_nonneg (hd : 1 ≤ d) (u : EuclideanSpace ℝ (Fin d)) : 0 ≤ ballKernel u :=
  mul_nonneg (ballKernelConst_pos hd).le (ballKernelRaw_nonneg u)

lemma continuous_ballKernel : Continuous (ballKernel (d := d)) :=
  continuous_const.mul continuous_ballKernelRaw

lemma integrable_ballKernel : Integrable (ballKernel (d := d)) volume :=
  integrable_ballKernelRaw.const_mul _

lemma integral_ballKernel_one (hd : 1 ≤ d) :
    ∫ u : EuclideanSpace ℝ (Fin d), ballKernel u ∂volume = 1 := by
  unfold ballKernel ballKernelConst
  rw [integral_const_mul, inv_mul_cancel₀ (integral_ballKernelRaw_pos hd).ne']

/-- Probability law `ballKernelMeasure d` with density `k(u) = c_d (1 - ‖u‖^2)_+^2`. -/
noncomputable def ballKernelMeasure (d : ℕ) : Measure (EuclideanSpace ℝ (Fin d)) :=
  volume.withDensity fun u => ENNReal.ofReal (ballKernel u)

lemma isProbabilityMeasure_ballKernelMeasure (hd : 1 ≤ d) :
    IsProbabilityMeasure (ballKernelMeasure d) := by
  constructor
  unfold ballKernelMeasure
  rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal integrable_ballKernel
      (Filter.Eventually.of_forall (ballKernel_nonneg hd)),
    integral_ballKernel_one hd, ENNReal.ofReal_one]

lemma integral_ballKernelMeasure {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hd : 1 ≤ d) (g : EuclideanSpace ℝ (Fin d) → E) :
    ∫ u, g u ∂(ballKernelMeasure d) = ∫ u, ballKernel u • g u ∂volume := by
  unfold ballKernelMeasure
  rw [integral_withDensity_eq_integral_toReal_smul
    (continuous_ballKernel.measurable.ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  congr 1; ext u
  rw [ENNReal.toReal_ofReal (ballKernel_nonneg hd u)]

lemma ballKernelMeasure_ae_ball (_hd : 1 ≤ d) :
    ∀ᵐ u ∂(ballKernelMeasure d), ‖u‖ < 1 := by
  rw [ae_iff]
  unfold ballKernelMeasure
  have hmeas : MeasurableSet {u : EuclideanSpace ℝ (Fin d) | ¬‖u‖ < 1} :=
    (isOpen_lt continuous_norm continuous_const).measurableSet.compl
  rw [withDensity_apply _ hmeas]
  have hzero : ∀ u ∈ {u : EuclideanSpace ℝ (Fin d) | ¬‖u‖ < 1},
      ENNReal.ofReal (ballKernel u) = 0 := by
    intro u hu
    have hge : 1 ≤ ‖u‖ := not_lt.mp hu
    simp [ballKernel, ballKernelRaw_eq_zero_of_ge hge]
  rw [setLIntegral_congr_fun hmeas hzero, lintegral_zero]

/-- Score vector `4 U / (1 - ‖U‖^2)` on the open unit ball (zero outside). -/
noncomputable def ballScore (u : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if ‖u‖ < 1 then (4 / (1 - ‖u‖ ^ 2)) • u else 0

lemma measurable_ballScore : Measurable (ballScore (d := d)) := by
  unfold ballScore
  have hset : MeasurableSet {u : EuclideanSpace ℝ (Fin d) | ‖u‖ < 1} :=
    (isOpen_lt continuous_norm continuous_const).measurableSet
  have h1 : Measurable (fun u : EuclideanSpace ℝ (Fin d) => (4 / (1 - ‖u‖ ^ 2)) • u) :=
    (measurable_const.div (measurable_const.sub (continuous_norm.pow 2).measurable)).smul measurable_id
  exact Measurable.ite hset h1 measurable_const

/-- Exact score second moment (Eq. (34)): `E[‖ballScore U‖^2] = 2 d (d + 4) ≤ 10 d^2`. -/
lemma integral_norm_sq_ballScore (hd : 1 ≤ d) :
    ∫ u : EuclideanSpace ℝ (Fin d), ‖ballScore u‖ ^ 2 ∂(ballKernelMeasure d) =
      2 * (d : ℝ) * ((d : ℝ) + 4) := by
  rw [integral_ballKernelMeasure hd]
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
  have hB_meas : MeasurableSet B := Metric.isOpen_ball.measurableSet
  have hsupp : (fun u : EuclideanSpace ℝ (Fin d) => ballKernel u * ‖ballScore u‖ ^ 2) =
      Set.indicator B (fun u => (16 * ballKernelConst d) * ‖u‖ ^ 2) := by
    ext u
    by_cases hu : u ∈ B
    · have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
      have hpos : 0 < 1 - ‖u‖ ^ 2 := by nlinarith [norm_nonneg u]
      rw [Set.indicator_of_mem hu]
      unfold ballKernel ballScore
      simp only [hlt, ↓reduceIte, ballKernelRaw_eq_of_lt hlt]
      rw [norm_smul, Real.norm_of_nonneg (div_nonneg (by norm_num) hpos.le)]
      field_simp [hpos.ne']
      ring
    · have hge : 1 ≤ ‖u‖ := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
      rw [Set.indicator_of_notMem hu]
      simp [ballKernel, ballKernelRaw_eq_zero_of_ge hge]
  simp only [smul_eq_mul]
  rw [hsupp, integral_indicator hB_meas, integral_const_mul,
    ball_integral_norm_pow hd (n := 2) (by omega)]
  unfold ballKernelConst
  rw [integral_ballKernelRaw hd]
  have hB_pos : 0 < volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
    Metric.isOpen_ball.measure_pos volume (Metric.nonempty_ball.mpr zero_lt_one)
  have hB_lt_top : volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) < ⊤ :=
    measure_ball_lt_top
  have hreal_ne : (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal ≠ 0 :=
    (ENNReal.toReal_pos hB_pos.ne' hB_lt_top.ne).ne'
  have hd2 : (d : ℝ) + 2 ≠ 0 := by positivity
  have hd4 : (d : ℝ) + 4 ≠ 0 := by positivity
  push_cast
  field_simp [hreal_ne, hd2, hd4]
  ring

lemma two_mul_d_mul_add_four_le (hd : 1 ≤ d) :
    2 * (d : ℝ) * ((d : ℝ) + 4) ≤ 10 * (d : ℝ) ^ 2 := by
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  nlinarith

end BallKernel

section BallSmoothing

variable {d : ℕ}

lemma hasDerivAt_max_zero_sq (s : ℝ) :
    HasDerivAt (fun t : ℝ => (max 0 t) ^ 2) (2 * max 0 s) s := by
  rcases lt_trichotomy s 0 with hs | rfl | hs
  · have hfilt : (fun t : ℝ => (max 0 t) ^ 2) =ᶠ[𝓝 s] fun _ => (0 : ℝ) := by
      filter_upwards [gt_mem_nhds hs] with t ht
      rw [max_eq_left ht.le, zero_pow (by norm_num)]
    have h0 := (hasDerivAt_const s (0 : ℝ)).congr_of_eventuallyEq hfilt
    simpa [max_eq_left hs.le] using h0
  · rw [max_self, mul_zero, hasDerivAt_iff_isLittleO]
    rw [Asymptotics.isLittleO_iff]
    intro c hc
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hc] with t ht
    rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at ht
    simp only [max_self, zero_pow (by norm_num : 2 ≠ 0), sub_zero, smul_eq_mul, mul_zero]
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), Real.norm_eq_abs]
    have hmax : max 0 t ≤ |t| := max_le (abs_nonneg t) (le_abs_self t)
    have hsq : (max 0 t) ^ 2 ≤ |t| ^ 2 := by nlinarith [le_max_left (0 : ℝ) t]
    nlinarith [abs_nonneg t, ht]
  · have hfilt : (fun t : ℝ => (max 0 t) ^ 2) =ᶠ[𝓝 s] fun t => t ^ 2 := by
      filter_upwards [lt_mem_nhds hs] with t ht
      rw [max_eq_right ht.le]
    have h1 := (hasDerivAt_pow 2 s).congr_of_eventuallyEq hfilt
    simpa [max_eq_right hs.le] using h1

lemma hasFDerivAt_norm_sq_euc (w : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun u : EuclideanSpace ℝ (Fin d) => ‖u‖ ^ 2) ((2 : ℝ) • innerSL ℝ w) w := by
  rw [hasFDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc
  filter_upwards [Metric.ball_mem_nhds w hc] with u hu
  rw [Metric.mem_ball, dist_eq_norm] at hu
  have hexp : ‖u‖ ^ 2 - ‖w‖ ^ 2 - ((2 : ℝ) • innerSL ℝ w) (u - w) = ‖u - w‖ ^ 2 := by
    have h1 := norm_add_sq_real w (u - w)
    rw [add_sub_cancel] at h1
    simp only [smul_apply, innerSL_apply_apply, smul_eq_mul]
    linarith
  rw [hexp, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  nlinarith [norm_nonneg (u - w)]

lemma hasFDerivAt_ballKernelRaw (w : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (ballKernelRaw (d := d)) (-(4 * max 0 (1 - ‖w‖ ^ 2)) • innerSL ℝ w) w := by
  have h1 : HasFDerivAt (fun u : EuclideanSpace ℝ (Fin d) => 1 - ‖u‖ ^ 2)
      ((-2 : ℝ) • innerSL ℝ w) w := by
    have hsub := (hasFDerivAt_const (1 : ℝ) w).sub (hasFDerivAt_norm_sq_euc w)
    convert hsub using 1
    ext v; simp
  have h2 := (hasDerivAt_max_zero_sq (1 - ‖w‖ ^ 2)).comp_hasFDerivAt w h1
  exact h2.congr_fderiv (by
    ext v
    simp only [smul_apply, innerSL_apply_apply, smul_eq_mul]
    ring)

/-- Smoothed loss `F(x) = E_{U ~ ballKernelMeasure}[f((1 - δ) x + δ U)]`. -/
noncomputable def ballSmooth (f : EuclideanSpace ℝ (Fin d) → ℝ) (δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ u, f ((1 - δ) • x + δ • u) ∂(ballKernelMeasure d)

/-- Unbiased one-point score vector `E_{U ~ ballKernelMeasure}[((1 - δ)/δ) f((1 - δ) x + δ U) score(U)]`. -/
noncomputable def ballSmoothGrad (f : EuclideanSpace ℝ (Fin d) → ℝ) (δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∫ u, (((1 - δ) / δ) * f ((1 - δ) • x + δ • u)) • ballScore u ∂(ballKernelMeasure d)

lemma ballSmooth_le_add_delta (hd : 1 ≤ d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    ballSmooth f δ x ≤ f x + δ := by
  have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
  unfold ballSmooth
  have hint_f : Integrable (fun u : EuclideanSpace ℝ (Fin d) => f ((1 - δ) • x + δ • u))
      (ballKernelMeasure d) := by
    refine Integrable.of_bound
      (hf.1.comp (continuous_const.add (continuous_id.const_smul δ)).measurable).aestronglyMeasurable 1 ?_
    filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
    have hmem : (1 - δ) • x + δ • u ∈ UnitBall d :=
      convex_unitBall hx (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
    have hbd := hf.2.2 _ hmem
    rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2
  calc ∫ u, f ((1 - δ) • x + δ • u) ∂(ballKernelMeasure d)
      ≤ ∫ _u, (f x + δ) ∂(ballKernelMeasure d) := by
        refine integral_mono_ae hint_f (integrable_const _) ?_
        filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
        have hu_mem : u ∈ UnitBall d := mem_unitBall_iff.mpr hu.le
        have hconv := hf.2.1.2 hx hu_mem (by linarith : 0 ≤ 1 - δ) hδ0.le (by ring)
        simp only [smul_eq_mul] at hconv
        have hfx := hf.2.2 x hx
        have hfu := hf.2.2 u hu_mem
        nlinarith
    _ = f x + δ := by simp

lemma ballSmooth_convexOn (hd : 1 ≤ d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    ConvexOn ℝ (UnitBall d) (ballSmooth f δ) := by
  have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
  have hint : ∀ x ∈ UnitBall d, Integrable (fun u => f ((1 - δ) • x + δ • u)) (ballKernelMeasure d) := by
    intro x hx
    refine Integrable.of_bound
      (hf.1.comp (continuous_const.add (continuous_id.const_smul δ)).measurable).aestronglyMeasurable 1 ?_
    filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
    have hmem : (1 - δ) • x + δ • u ∈ UnitBall d :=
      convex_unitBall hx (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
    have hbd := hf.2.2 _ hmem
    rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2
  refine ⟨convex_unitBall, fun x hx y hy a b ha hb hab => ?_⟩
  unfold ballSmooth
  simp only [smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hint x hx).const_mul a) ((hint y hy).const_mul b)]
  refine integral_mono_ae (hint _ (convex_unitBall hx hy ha hb hab))
    (((hint x hx).const_mul a).add ((hint y hy).const_mul b)) ?_
  filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
  have hu_mem : u ∈ UnitBall d := mem_unitBall_iff.mpr hu.le
  have hx_mem : (1 - δ) • x + δ • u ∈ UnitBall d :=
    convex_unitBall hx hu_mem (by linarith) hδ0.le (by ring)
  have hy_mem : (1 - δ) • y + δ • u ∈ UnitBall d :=
    convex_unitBall hy hu_mem (by linarith) hδ0.le (by ring)
  have hcomb : (1 - δ) • (a • x + b • y) + δ • u =
      a • ((1 - δ) • x + δ • u) + b • ((1 - δ) • y + δ • u) := by
    calc (1 - δ) • (a • x + b • y) + δ • u
        = (1 - δ) • (a • x + b • y) + (a + b) • (δ • u) := by rw [hab, one_smul]
      _ = a • ((1 - δ) • x + δ • u) + b • ((1 - δ) • y + δ • u) := by module
  rw [hcomb]
  simpa [smul_eq_mul] using hf.2.1.2 hx_mem hy_mem ha hb hab

/-- Zero extension of a function outside `UnitBall d`. -/
noncomputable def zeroExtUnitBall (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (y : EuclideanSpace ℝ (Fin d)) : ℝ := by
  classical
  exact if y ∈ UnitBall d then f y else 0

/-- Exact Fréchet derivative of the zero-extended smoothed loss on `ℝ^d` equals `ballSmoothGrad` on `UnitBall d`. -/
lemma hasFDerivAt_ballSmooth_ext (hd : 1 ≤ d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    HasFDerivAt (fun z => ∫ u, zeroExtUnitBall f ((1 - δ) • z + δ • u) ∂(ballKernelMeasure d))
      (innerSL ℝ (ballSmoothGrad f δ x)) x := by
  classical
  let fExt : EuclideanSpace ℝ (Fin d) → ℝ := zeroExtUnitBall f
  have hfExt_eq : ∀ y, fExt y = if y ∈ UnitBall d then f y else 0 := fun y => by
    simp [fExt, zeroExtUnitBall]
  have hfExt_meas : Measurable fExt := by
    have heq : fExt = fun y => if y ∈ UnitBall d then f y else 0 := funext hfExt_eq
    rw [heq]
    exact Measurable.ite Metric.isClosed_closedBall.measurableSet hf.1 measurable_const
  have hfExt_bounds : ∀ y, 0 ≤ fExt y ∧ fExt y ≤ 1 := fun y => by
    rw [hfExt_eq y]
    split_ifs with hy
    · exact hf.2.2 y hy
    · norm_num
  have hB_lt_top : volume (UnitBall d) < ⊤ := measure_closedBall_lt_top
  -- Rewrite `∫ u, fExt ((1 - δ) • z + δ • u) ∂ballKernelMeasure` by change of variables `y = (1 - δ) • z + δ • u`.
  have hcov : ∀ z : EuclideanSpace ℝ (Fin d),
      (∫ u, fExt ((1 - δ) • z + δ • u) ∂(ballKernelMeasure d)) =
        (δ ^ d)⁻¹ * ∫ y, fExt y * ballKernel (δ⁻¹ • (y - (1 - δ) • z)) ∂volume := by
    intro z
    rw [integral_ballKernelMeasure hd]
    simp only [smul_eq_mul]
    have hshift : ∫ u, ballKernel u * fExt ((1 - δ) • z + δ • u) ∂volume =
        (δ ^ d)⁻¹ * ∫ v, ballKernel (δ⁻¹ • v) * fExt ((1 - δ) • z + v) ∂volume := by
      have h1 := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (fun v => ballKernel (δ⁻¹ • v) * fExt ((1 - δ) • z + v)) δ (hR := hδ0.le)
      simp only [finrank_euclideanSpace_fin, smul_eq_mul] at h1
      rw [← h1]
      congr 1; ext u
      rw [inv_smul_smul₀ hδ0.ne']
    rw [hshift]
    congr 1
    have htrans := integral_add_left_eq_self
      (fun y => fExt y * ballKernel (δ⁻¹ • (y - (1 - δ) • z))) ((1 - δ) • z) (μ := volume)
    rw [← htrans]
    congr 1; ext v
    simp only [add_sub_cancel_left, mul_comm]
  have hfun_eq : (fun z => ∫ u, fExt ((1 - δ) • z + δ • u) ∂(ballKernelMeasure d)) =
      fun z => (δ ^ d)⁻¹ * ∫ y, fExt y * ballKernel (δ⁻¹ • (y - (1 - δ) • z)) ∂volume :=
    funext hcov
  rw [hfun_eq]
  -- Differentiate under the integral sign using `hasFDerivAt_integral_of_dominated_of_fderiv_le`.
  let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ :=
    fun z y => fExt y * ballKernel (δ⁻¹ • (y - (1 - δ) • z))
  let F' : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) →
      EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ :=
    fun z y =>
      (fExt y * ballKernelConst d * ((1 - δ) / δ) *
        (4 * max 0 (1 - ‖δ⁻¹ • (y - (1 - δ) • z)‖ ^ 2))) •
        innerSL ℝ (δ⁻¹ • (y - (1 - δ) • z))
  have hdiff_pt : ∀ y z : EuclideanSpace ℝ (Fin d), HasFDerivAt (fun z' => F z' y) (F' z y) z := by
    intro y z
    let w : EuclideanSpace ℝ (Fin d) := δ⁻¹ • (y - (1 - δ) • z)
    have hw_deriv : HasFDerivAt (fun z' : EuclideanSpace ℝ (Fin d) => δ⁻¹ • (y - (1 - δ) • z'))
        ((-((1 - δ) / δ)) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z := by
      have h1 : HasFDerivAt (fun z' : EuclideanSpace ℝ (Fin d) => (1 - δ) • z')
          ((1 - δ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z :=
        (hasFDerivAt_id z).const_smul (1 - δ)
      have h2 : HasFDerivAt (fun z' : EuclideanSpace ℝ (Fin d) => δ⁻¹ • (y - (1 - δ) • z'))
          (δ⁻¹ • ((0 : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d)) -
            (1 - δ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d)))) z :=
        ((hasFDerivAt_const y z).sub h1).const_smul δ⁻¹
      exact h2.congr_fderiv (by
        ext v i
        simp only [smul_apply, sub_apply, zero_apply, ContinuousLinearMap.id_apply,
          PiLp.smul_apply, PiLp.sub_apply, PiLp.zero_apply, smul_eq_mul]
        field_simp [hδ0.ne']
        ring)
    have hk_deriv : HasFDerivAt (fun z' => ballKernel (δ⁻¹ • (y - (1 - δ) • z')))
        ((ballKernelConst d * ((1 - δ) / δ) * (4 * max 0 (1 - ‖w‖ ^ 2))) • innerSL ℝ w) z := by
      have hcomp := ((hasFDerivAt_ballKernelRaw w).comp z hw_deriv).const_mul (ballKernelConst d)
      exact hcomp.congr_fderiv (by
        ext v
        simp only [smul_apply, ContinuousLinearMap.comp_apply,
          ContinuousLinearMap.id_apply, innerSL_apply_apply,
          smul_eq_mul, real_inner_smul_right]
        ring)
    have hmul := hk_deriv.const_mul (fExt y)
    exact hmul.congr_fderiv (by
      ext v
      simp only [F', w, smul_apply, innerSL_apply_apply, smul_eq_mul]
      ring)
  have hF_meas : ∀ z, AEStronglyMeasurable (F z) volume := fun z =>
    (hfExt_meas.mul (continuous_ballKernel.measurable.comp
      ((measurable_id.sub measurable_const).const_smul δ⁻¹))).aestronglyMeasurable
  have hF_int : Integrable (F x) volume := by
    refine Integrable.mono' (integrable_indicator_iff Metric.isClosed_closedBall.measurableSet |>.mpr
      (integrableOn_const hB_lt_top.ne (C := ballKernelConst d))) (hF_meas x) ?_
    filter_upwards with y
    by_cases hy : y ∈ UnitBall d
    · rw [Set.indicator_of_mem hy, Real.norm_eq_abs, abs_of_nonneg
        (mul_nonneg (hfExt_bounds y).1 (ballKernel_nonneg hd _))]
      have hbk : ballKernel (δ⁻¹ • (y - (1 - δ) • x)) ≤ ballKernelConst d := by
        unfold ballKernel ballKernelRaw
        have hle : (max 0 (1 - ‖δ⁻¹ • (y - (1 - δ) • x)‖ ^ 2)) ^ 2 ≤ 1 := by
          have h1 : max 0 (1 - ‖δ⁻¹ • (y - (1 - δ) • x)‖ ^ 2) ≤ 1 :=
            max_le zero_le_one (by nlinarith [sq_nonneg ‖δ⁻¹ • (y - (1 - δ) • x)‖])
          nlinarith [le_max_left (0 : ℝ) (1 - ‖δ⁻¹ • (y - (1 - δ) • x)‖ ^ 2)]
        exact mul_le_of_le_one_right (ballKernelConst_pos hd).le hle
      exact mul_le_of_le_one_left (ballKernelConst_pos hd).le (hfExt_bounds y).2 |>.trans_eq rfl
        |> fun _ => le_trans (mul_le_mul (hfExt_bounds y).2 hbk (ballKernel_nonneg hd _) zero_le_one) (by simp)
    · rw [Set.indicator_of_notMem hy]
      simp only [F, hfExt_eq, hy, ↓reduceIte, zero_mul, norm_zero, le_rfl]
  have hF'_meas : AEStronglyMeasurable (F' x) volume := by
    have hcoef : Measurable (fun y : EuclideanSpace ℝ (Fin d) =>
        fExt y * ballKernelConst d * ((1 - δ) / δ) *
          (4 * max 0 (1 - ‖δ⁻¹ • (y - (1 - δ) • x)‖ ^ 2))) :=
      (((hfExt_meas.mul measurable_const).mul measurable_const).mul
        (measurable_const.mul (measurable_const.max (measurable_const.sub
          (((continuous_id.sub continuous_const).const_smul δ⁻¹).norm.pow 2).measurable))))
    have hmap : Continuous (fun y : EuclideanSpace ℝ (Fin d) => innerSL ℝ (δ⁻¹ • (y - (1 - δ) • x))) :=
      (innerSL ℝ).continuous.comp ((continuous_id.sub continuous_const).const_smul δ⁻¹)
    exact (hcoef.smul hmap.measurable).aestronglyMeasurable
  let Cbd : ℝ := ballKernelConst d * ((1 - δ) / δ) * 4
  let bound : EuclideanSpace ℝ (Fin d) → ℝ := Set.indicator (UnitBall d) fun _ => Cbd
  have hbound_int : Integrable bound volume :=
    (integrable_indicator_iff Metric.isClosed_closedBall.measurableSet).mpr
      (integrableOn_const hB_lt_top.ne)
  have h_bound : ∀ᵐ y ∂volume, ∀ z ∈ Set.univ, ‖F' z y‖ ≤ bound y := by
    filter_upwards with y z _
    by_cases hy : y ∈ UnitBall d
    · dsimp [bound]; rw [Set.indicator_of_mem hy]
      set w := δ⁻¹ • (y - (1 - δ) • z)
      have hcoef_nn : 0 ≤ fExt y * ballKernelConst d * ((1 - δ) / δ) * (4 * max 0 (1 - ‖w‖ ^ 2)) :=
        mul_nonneg (mul_nonneg (mul_nonneg (hfExt_bounds y).1 (ballKernelConst_pos hd).le)
          (div_nonneg (by linarith) hδ0.le)) (mul_nonneg (by norm_num) (le_max_left _ _))
      have hnorm_in : ‖innerSL ℝ w‖ ≤ ‖w‖ :=
        ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg w) fun v => by
          simpa [innerSL_apply_apply] using abs_real_inner_le_norm w v
      dsimp [F']
      rw [norm_smul, Real.norm_of_nonneg hcoef_nn]
      refine le_trans (mul_le_mul_of_nonneg_left hnorm_in hcoef_nn) ?_
      by_cases hw : ‖w‖ < 1
      · have hm : max 0 (1 - ‖w‖ ^ 2) ≤ 1 := max_le zero_le_one (by nlinarith [norm_nonneg w])
        have hf1 : fExt y ≤ 1 := (hfExt_bounds y).2
        have hprod : fExt y * (4 * max 0 (1 - ‖w‖ ^ 2)) * ‖w‖ ≤ 4 := by
          have h1 : 4 * max 0 (1 - ‖w‖ ^ 2) ≤ 4 := by linarith
          have h2 : fExt y * (4 * max 0 (1 - ‖w‖ ^ 2)) ≤ 4 := by
            have := mul_le_mul hf1 h1 (mul_nonneg (by norm_num) (le_max_left _ _)) zero_le_one
            linarith
          have h3 := mul_le_mul h2 hw.le (norm_nonneg w) (by norm_num)
          linarith
        have hpos_bc : 0 ≤ ballKernelConst d * ((1 - δ) / δ) :=
          mul_nonneg (ballKernelConst_pos hd).le (div_nonneg (by linarith) hδ0.le)
        calc fExt y * ballKernelConst d * ((1 - δ) / δ) * (4 * max 0 (1 - ‖w‖ ^ 2)) * ‖w‖
            = (ballKernelConst d * ((1 - δ) / δ)) * (fExt y * (4 * max 0 (1 - ‖w‖ ^ 2)) * ‖w‖) := by ring
          _ ≤ (ballKernelConst d * ((1 - δ) / δ)) * 4 := mul_le_mul_of_nonneg_left hprod hpos_bc
          _ = Cbd := rfl
      · push Not at hw
        have hm0 : max 0 (1 - ‖w‖ ^ 2) = 0 := max_eq_left (by nlinarith [norm_nonneg w])
        rw [hm0]; simp only [mul_zero, zero_mul]
        exact mul_nonneg (mul_nonneg (ballKernelConst_pos hd).le (div_nonneg (by linarith) hδ0.le))
          (by norm_num)
    · dsimp [bound]; rw [Set.indicator_of_notMem hy]
      simp only [F', hfExt_eq, hy, ↓reduceIte, zero_mul, zero_smul, norm_zero, le_rfl]
  have hderiv_int := (hasFDerivAt_integral_of_dominated_of_fderiv_le
    (s := Set.univ) Filter.univ_mem (Filter.Eventually.of_forall hF_meas) hF_int hF'_meas
    h_bound hbound_int (Filter.Eventually.of_forall fun y z _ => hdiff_pt y z)).const_mul (δ ^ d)⁻¹
  -- Identify `(δ ^ d)⁻¹ • ∫ y, F' x y ∂volume` with `innerSL ℝ (ballSmoothGrad f δ x)`.
  refine hderiv_int.congr_fderiv (Eq.symm ?_)
  ext v
  have hint_F' : Integrable (F' x) volume :=
    hbound_int.mono' hF'_meas (h_bound.mono fun y hy => hy x (Set.mem_univ _))
  rw [smul_apply, ContinuousLinearMap.integral_apply hint_F',
    innerSL_apply_apply, smul_eq_mul]
  -- Evaluate the RHS by changing variables back `y = (1 - δ) • x + δ • u`.
  have hback : (δ ^ d)⁻¹ * ∫ y, F' x y v ∂volume =
      ∫ u, inner ℝ ((((1 - δ) / δ) * f ((1 - δ) • x + δ • u)) • ballScore u) v ∂(ballKernelMeasure d) := by
    have hcov_v :
        (∫ u, inner ℝ ((((1 - δ) / δ) * fExt ((1 - δ) • x + δ • u)) • ballScore u) v ∂(ballKernelMeasure d)) =
          (δ ^ d)⁻¹ * ∫ y, F' x y v ∂volume := by
      rw [integral_ballKernelMeasure hd]
      simp only [smul_eq_mul]
      have h1 := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (fun w => ballKernel (δ⁻¹ • w) *
          inner ℝ ((((1 - δ) / δ) * fExt ((1 - δ) • x + w)) • ballScore (δ⁻¹ • w)) v) δ (hR := hδ0.le)
      simp only [finrank_euclideanSpace_fin, smul_eq_mul] at h1
      have hlhs : ∫ u, ballKernel u *
            inner ℝ ((((1 - δ) / δ) * fExt ((1 - δ) • x + δ • u)) • ballScore u) v ∂volume =
          (δ ^ d)⁻¹ * ∫ w, ballKernel (δ⁻¹ • w) *
            inner ℝ ((((1 - δ) / δ) * fExt ((1 - δ) • x + w)) • ballScore (δ⁻¹ • w)) v ∂volume := by
        rw [← h1]; congr 1; ext u; rw [inv_smul_smul₀ hδ0.ne']
      rw [hlhs]
      congr 1
      have htrans := integral_add_left_eq_self
        (fun y => ballKernel (δ⁻¹ • (y - (1 - δ) • x)) *
          inner ℝ ((((1 - δ) / δ) * fExt y) • ballScore (δ⁻¹ • (y - (1 - δ) • x))) v)
        ((1 - δ) • x) (μ := volume)
      have hshift_eq : ∫ w, ballKernel (δ⁻¹ • w) *
            inner ℝ ((((1 - δ) / δ) * fExt ((1 - δ) • x + w)) • ballScore (δ⁻¹ • w)) v ∂volume =
          ∫ y, ballKernel (δ⁻¹ • (y - (1 - δ) • x)) *
            inner ℝ ((((1 - δ) / δ) * fExt y) • ballScore (δ⁻¹ • (y - (1 - δ) • x))) v ∂volume := by
        rw [← htrans]
        congr 1; ext w; simp only [add_sub_cancel_left]
      rw [hshift_eq]
      congr 1; ext y
      dsimp [F']
      set w := δ⁻¹ • (y - (1 - δ) • x)
      simp only [smul_apply, innerSL_apply_apply, smul_eq_mul, real_inner_smul_left]
      by_cases hw : ‖w‖ < 1
      · have hpos : 0 < 1 - ‖w‖ ^ 2 := by nlinarith [norm_nonneg w]
        unfold ballKernel ballScore
        simp only [hw, ↓reduceIte, ballKernelRaw_eq_of_lt hw, max_eq_right hpos.le,
          real_inner_smul_left]
        field_simp [hpos.ne']
      · push Not at hw
        have hle0 : 1 - ‖w‖ ^ 2 ≤ 0 := by nlinarith [norm_nonneg w]
        unfold ballKernel ballScore
        simp only [not_lt.mpr hw, ↓reduceIte, ballKernelRaw_eq_zero_of_ge hw, max_eq_left hle0,
          inner_zero_left, mul_zero, zero_mul]
    rw [← hcov_v]
    refine integral_congr_ae ?_
    filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
    have hmem : (1 - δ) • x + δ • u ∈ UnitBall d :=
      convex_unitBall hx (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
    simp [hfExt_eq, hmem]
  rw [hback]
  -- Pull `inner ℝ · v` outside the Bochner integral defining `ballSmoothGrad f δ x`.
  have hint_g : Integrable (fun u : EuclideanSpace ℝ (Fin d) =>
      (((1 - δ) / δ) * f ((1 - δ) • x + δ • u)) • ballScore u) (ballKernelMeasure d) := by
    have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
    have hmeas_g : Measurable (fun u : EuclideanSpace ℝ (Fin d) =>
        (((1 - δ) / δ) * f ((1 - δ) • x + δ • u)) • ballScore u) :=
      (measurable_const.mul (hf.1.comp (continuous_const.add (continuous_id.const_smul δ)).measurable)).smul
        measurable_ballScore
    -- Dominate norm by `((1 - δ)/δ) * (1 + ‖ballScore u‖^2)` which is integrable.
    have hint_sq : Integrable (fun u : EuclideanSpace ℝ (Fin d) => ‖ballScore u‖ ^ 2) (ballKernelMeasure d) := by
      have hmeas_sq : Measurable (fun u : EuclideanSpace ℝ (Fin d) => ‖ballScore u‖ ^ 2) :=
        measurable_ballScore.norm.pow_const 2
      rw [ballKernelMeasure]
      rw [integrable_withDensity_iff (continuous_ballKernel.measurable.ennreal_ofReal)
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
      let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
      have hB_lt_top : volume B < ⊤ := measure_ball_lt_top
      refine Integrable.mono' (integrable_indicator_iff Metric.isOpen_ball.measurableSet |>.mpr
        (integrableOn_const hB_lt_top.ne (C := 16 * ballKernelConst d)))
        ((hmeas_sq.aestronglyMeasurable).mul
          (continuous_ballKernel.measurable.ennreal_ofReal.ennreal_toReal.aestronglyMeasurable)) ?_
      filter_upwards with u
      rw [ENNReal.toReal_ofReal (ballKernel_nonneg hd u), Real.norm_eq_abs,
        abs_of_nonneg (mul_nonneg (sq_nonneg _) (ballKernel_nonneg hd u))]
      by_cases hu : u ∈ B
      · have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
        have hpos : 0 < 1 - ‖u‖ ^ 2 := by nlinarith [norm_nonneg u]
        rw [Set.indicator_of_mem hu]
        unfold ballKernel ballScore
        simp only [hlt, ↓reduceIte, ballKernelRaw_eq_of_lt hlt]
        rw [norm_smul, Real.norm_of_nonneg (div_nonneg (by norm_num) hpos.le)]
        have hid : (4 / (1 - ‖u‖ ^ 2) * ‖u‖) ^ 2 * (ballKernelConst d * (1 - ‖u‖ ^ 2) ^ 2) =
            16 * ballKernelConst d * ‖u‖ ^ 2 := by field_simp [hpos.ne']; ring
        rw [hid]
        have hu2 : ‖u‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg u]
        nlinarith [ballKernelConst_pos hd]
      · have hge : 1 ≤ ‖u‖ := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
        rw [Set.indicator_of_notMem hu, ballKernel, ballKernelRaw_eq_zero_of_ge hge, mul_zero, mul_zero]
    refine Integrable.mono' (((integrable_const (1 : ℝ)).add hint_sq).const_mul ((1 - δ) / δ))
      hmeas_g.aestronglyMeasurable ?_
    filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
    have hmem : (1 - δ) • x + δ • u ∈ UnitBall d :=
      convex_unitBall hx (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
    have hfbd := hf.2.2 _ hmem
    rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hfbd.1)]
    have h1 : ‖ballScore u‖ ≤ 1 + ‖ballScore u‖ ^ 2 := by nlinarith [sq_nonneg (‖ballScore u‖ - 1)]
    have h2 : ((1 - δ) / δ) * f ((1 - δ) • x + δ • u) ≤ (1 - δ) / δ :=
      mul_le_of_le_one_right (div_nonneg (by linarith) hδ0.le) hfbd.2
    exact mul_le_mul h2 h1 (norm_nonneg _) (div_nonneg (by linarith) hδ0.le)
  unfold ballSmoothGrad
  exact (((innerSL ℝ).flip v).integral_comp_comm hint_g).symm

/-- Supporting hyperplane inequality for `ballSmooth f δ` at any `x, x' ∈ UnitBall d`
(including boundary centers `‖x‖ = 1`). -/
lemma ballSmooth_supporting_ineq (hd : 1 ≤ d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1)
    {x x' : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) (hx' : x' ∈ UnitBall d) :
    ballSmooth f δ x - ballSmooth f δ x' ≤ inner ℝ (ballSmoothGrad f δ x) (x - x') := by
  classical
  let FExt : EuclideanSpace ℝ (Fin d) → ℝ :=
    fun z => ∫ u, zeroExtUnitBall f ((1 - δ) • z + δ • u) ∂(ballKernelMeasure d)
  have hFExt_eq : ∀ z ∈ UnitBall d, FExt z = ballSmooth f δ z := by
    intro z hz
    refine integral_congr_ae ?_
    filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
    have hmem : (1 - δ) • z + δ • u ∈ UnitBall d :=
      convex_unitBall hz (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
    simp [zeroExtUnitBall, hmem]
  have hderiv_line : HasDerivAt (fun t : ℝ => FExt (x + t • (x' - x)))
      (inner ℝ (ballSmoothGrad f δ x) (x' - x)) 0 := by
    have hline : HasDerivAt (fun t : ℝ => x + t • (x' - x)) (x' - x) 0 := by
      have h1 := ((hasDerivAt_id (0 : ℝ)).smul_const (x' - x)).const_add x
      simpa using h1
    have hfderiv0 : HasFDerivAt FExt (innerSL ℝ (ballSmoothGrad f δ x)) (x + (0 : ℝ) • (x' - x)) := by
      simpa using hasFDerivAt_ballSmooth_ext hd hf hδ0 hδ1 hx
    have hcomp := hfderiv0.comp_hasDerivAt (0 : ℝ) hline
    rw [innerSL_apply_apply] at hcomp
    exact hcomp
  have hsecant : ∀ t ∈ Ioc (0 : ℝ) 1,
      (FExt (x + t • (x' - x)) - FExt x) / t ≤ ballSmooth f δ x' - ballSmooth f δ x := by
    intro t ht
    have hcomb : x + t • (x' - x) = (1 - t) • x + t • x' := by
      rw [smul_sub, sub_smul, one_smul]; abel
    have hmem : x + t • (x' - x) ∈ UnitBall d := by
      rw [hcomb]; exact convex_unitBall hx hx' (by linarith [ht.2]) ht.1.le (by ring)
    rw [hFExt_eq _ hmem, hFExt_eq _ hx, hcomb]
    have hconv := (ballSmooth_convexOn hd hf hδ0 hδ1).2 hx hx' (by linarith [ht.2] : (0 : ℝ) ≤ 1 - t) ht.1.le (by ring)
    simp only [smul_eq_mul] at hconv
    rw [div_le_iff₀ ht.1]
    linarith
  have hslope : Tendsto (fun t : ℝ => (FExt (x + t • (x' - x)) - FExt x) / t)
      (𝓝[>] (0 : ℝ)) (𝓝 (inner ℝ (ballSmoothGrad f δ x) (x' - x))) := by
    have h := hderiv_line.tendsto_slope_zero_right
    simpa [slope_def_field, zero_smul, add_zero, div_eq_inv_mul] using h
  have hle : inner ℝ (ballSmoothGrad f δ x) (x' - x) ≤ ballSmooth f δ x' - ballSmooth f δ x := by
    refine le_of_tendsto hslope ?_
    filter_upwards [Ioc_mem_nhdsGT zero_lt_one] with t ht
    exact hsecant t ht
  have hneg : inner ℝ (ballSmoothGrad f δ x) (x' - x) = -inner ℝ (ballSmoothGrad f δ x) (x - x') := by
    rw [← inner_neg_right, neg_sub]
  linarith

end BallSmoothing

section OnePointOGD

variable {d T : ℕ}

/-- Recursive OGD center `x_t` computed from the draw tape `U` and observed history `h`. -/
noncomputable def ogdCenter (δ α : ℝ) (U : Fin T → EuclideanSpace ℝ (Fin d)) :
    ∀ n : ℕ, n ≤ T → (Fin n → EuclideanSpace ℝ (Fin d) × ℝ) → EuclideanSpace ℝ (Fin d)
  | 0, _, _ => 0
  | n + 1, hn, h =>
    let prev := ogdCenter δ α U n (Nat.le_of_succ_le hn) (fun i => h ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
    let z := (h ⟨n, Nat.lt_succ_self n⟩).2
    let g := (((1 - δ) / δ) * z) • ballScore (U ⟨n, hn⟩)
    projBall (prev - α • g)

lemma ogdCenter_mem (δ α : ℝ) (U : Fin T → EuclideanSpace ℝ (Fin d)) :
    ∀ (n : ℕ) (hn : n ≤ T) (h : Fin n → EuclideanSpace ℝ (Fin d) × ℝ),
      ogdCenter δ α U n hn h ∈ UnitBall d
  | 0, _, _ => zero_mem_unitBall
  | _ + 1, _, _ => projBall_mem _

lemma measurable_ogdCenter (δ α : ℝ) :
    ∀ (n : ℕ) (hn : n ≤ T),
      Measurable (fun p : (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin n → EuclideanSpace ℝ (Fin d) × ℝ) =>
        ogdCenter δ α p.1 n hn p.2)
  | 0, _ => measurable_const
  | n + 1, hn => by
    let φ : ((Fin T → EuclideanSpace ℝ (Fin d)) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ)) →
        ((Fin T → EuclideanSpace ℝ (Fin d)) × (Fin n → EuclideanSpace ℝ (Fin d) × ℝ)) :=
      fun p => (p.1, fun i => p.2 ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
    have hφ : Measurable φ :=
      measurable_fst.prodMk (measurable_pi_iff.mpr fun i =>
        (measurable_pi_apply (⟨i.1, Nat.lt_succ_of_lt i.2⟩ : Fin (n + 1))).comp measurable_snd)
    have hprev : Measurable (fun p : (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ) =>
        ogdCenter δ α p.1 n (Nat.le_of_succ_le hn) (fun i => p.2 ⟨i.1, Nat.lt_succ_of_lt i.2⟩)) :=
      (measurable_ogdCenter δ α n (Nat.le_of_succ_le hn)).comp hφ
    have hz : Measurable (fun p : (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ) =>
        (p.2 ⟨n, Nat.lt_succ_self n⟩).2) :=
      measurable_snd.comp ((measurable_pi_apply _).comp measurable_snd)
    have hsc : Measurable (fun p : (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ) =>
        ballScore (p.1 ⟨n, hn⟩)) :=
      measurable_ballScore.comp ((measurable_pi_apply _).comp measurable_fst)
    have hg : Measurable (fun p : (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ) =>
        ((((1 - δ) / δ) * (p.2 ⟨n, Nat.lt_succ_self n⟩).2) • ballScore (p.1 ⟨n, hn⟩))) :=
      (measurable_const.mul hz).smul hsc
    exact measurable_projBall.comp (hprev.sub (hg.const_smul α))

/-- Clamp `u` to the open ball (identity a.e. under `ballKernelMeasure d`). -/
noncomputable def clampOpenBall (u : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if ‖u‖ < 1 then u else 0

lemma clampOpenBall_mem (u : EuclideanSpace ℝ (Fin d)) : clampOpenBall u ∈ UnitBall d := by
  unfold clampOpenBall
  split_ifs with h
  · exact mem_unitBall_iff.mpr h.le
  · exact zero_mem_unitBall

lemma measurable_clampOpenBall : Measurable (clampOpenBall (d := d)) := by
  unfold clampOpenBall
  exact Measurable.ite (isOpen_lt continuous_norm continuous_const).measurableSet measurable_id measurable_const

/-- One-point smoothed OGD `Policy` for Theorem 3. -/
noncomputable def ogdPolicy (d T : ℕ) (hd : 1 ≤ d) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1)
    (α : ℝ) : Policy d T where
  Seed := Fin T → EuclideanSpace ℝ (Fin d)
  measSeed := inferInstance
  seedLaw := Measure.pi fun _ : Fin T => ballKernelMeasure d
  isProb := by have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd; infer_instance
  choose := fun t U h =>
    (1 - δ) • ogdCenter δ α U t.1 t.isLt.le h + δ • clampOpenBall (U t)
  choose_mem := fun t U h =>
    convex_unitBall (ogdCenter_mem δ α U t.1 t.isLt.le h) (clampOpenBall_mem (U t))
      (by linarith) hδ0.le (by ring)
  choose_measurable := fun t => by
    let PType := (Fin T → EuclideanSpace ℝ (Fin d)) × (Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ)
    change Measurable (fun p : PType =>
      (1 - δ) • ogdCenter δ α p.1 t.1 t.isLt.le p.2 + δ • clampOpenBall (p.1 t))
    have h1 : Measurable (fun p : PType => (1 - δ) • ogdCenter δ α p.1 t.1 t.isLt.le p.2) :=
      (measurable_ogdCenter δ α t.1 t.isLt.le).const_smul (1 - δ)
    have h2 : Measurable (fun p : PType => δ • clampOpenBall (p.1 t)) :=
      (measurable_clampOpenBall.comp
        ((measurable_pi_apply t).comp
          (measurable_fst (α := Fin T → EuclideanSpace ℝ (Fin d))
            (β := Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ)))).const_smul δ
    exact h1.add h2

/-- Direct recursive OGD trajectory driven by oblivious loss sequence `f` and noise tape `U`. -/
noncomputable def ogdTraj (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (δ α : ℝ)
    (U : Fin T → EuclideanSpace ℝ (Fin d)) : ℕ → EuclideanSpace ℝ (Fin d)
  | 0 => 0
  | n + 1 =>
    if hn : n < T then
      let x := ogdTraj f δ α U n
      let y := (1 - δ) • x + δ • clampOpenBall (U ⟨n, hn⟩)
      let g := (((1 - δ) / δ) * f ⟨n, hn⟩ y) • ballScore (U ⟨n, hn⟩)
      projBall (x - α • g)
    else ogdTraj f δ α U n

lemma ogdTraj_mem (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (δ α : ℝ)
    (U : Fin T → EuclideanSpace ℝ (Fin d)) : ∀ n, ogdTraj f δ α U n ∈ UnitBall d
  | 0 => zero_mem_unitBall
  | n + 1 => by
    unfold ogdTraj
    split_ifs
    · exact projBall_mem _
    · exact ogdTraj_mem f δ α U n

lemma ogdTraj_congr_lt (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (δ α : ℝ)
    {U₁ U₂ : Fin T → EuclideanSpace ℝ (Fin d)} :
    ∀ n, (∀ i : Fin T, i.1 < n → U₁ i = U₂ i) → ogdTraj f δ α U₁ n = ogdTraj f δ α U₂ n
  | 0, _ => rfl
  | n + 1, h => by
    unfold ogdTraj
    split_ifs with hn
    · have hprev := ogdTraj_congr_lt f δ α n (fun i hi => h i (Nat.lt_succ_of_lt hi))
      have hcur : U₁ ⟨n, hn⟩ = U₂ ⟨n, hn⟩ := h ⟨n, hn⟩ (Nat.lt_succ_self n)
      rw [hprev, hcur]
    · exact ogdTraj_congr_lt f δ α n (fun i hi => h i (Nat.lt_succ_of_lt hi))

lemma measurable_ogdTraj {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : ∀ t, Measurable (f t)) (δ α : ℝ) :
    ∀ n, Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => ogdTraj f δ α U n)
  | 0 => measurable_const
  | n + 1 => by
    unfold ogdTraj
    split_ifs with hn
    · have hx := measurable_ogdTraj hf δ α n
      have hy : Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) =>
          (1 - δ) • ogdTraj f δ α U n + δ • clampOpenBall (U ⟨n, hn⟩)) :=
        (hx.const_smul (1 - δ)).add
          ((measurable_clampOpenBall.comp (measurable_pi_apply (⟨n, hn⟩ : Fin T))).const_smul δ)
      have hg : Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) =>
          (((1 - δ) / δ) * f ⟨n, hn⟩ ((1 - δ) • ogdTraj f δ α U n + δ • clampOpenBall (U ⟨n, hn⟩))) •
            ballScore (U ⟨n, hn⟩)) :=
        (measurable_const.mul ((hf ⟨n, hn⟩).comp hy)).smul
          (measurable_ballScore.comp (measurable_pi_apply (⟨n, hn⟩ : Fin T)))
      exact measurable_projBall.comp (hx.sub (hg.const_smul α))
    · exact measurable_ogdTraj hf δ α n

/-- `ogdCenter` evaluated on `playPrefix (ogdPolicy ...)` equals `ogdTraj`. -/
lemma ogdCenter_playPrefix_eq (hd : 1 ≤ d) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1) (α : ℝ)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (U : Fin T → EuclideanSpace ℝ (Fin d)) :
    ∀ (n : ℕ) (hn : n ≤ T),
      ogdCenter δ α U n hn (playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U n hn) =
        ogdTraj f δ α U n
  | 0, _ => rfl
  | n + 1, hn => by
    have hnlt : n < T := hn
    have hih := ogdCenter_playPrefix_eq hd hδ0 hδ1 α f U n (Nat.le_of_succ_le hn)
    unfold ogdCenter ogdTraj
    simp only [hnlt, ↓reduceDIte]
    have hpref : (fun i : Fin n => playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U (n + 1) hn
        ⟨i.1, Nat.lt_succ_of_lt i.2⟩) =
        playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U n (Nat.le_of_succ_le hn) := by
      ext i <;> simp [playPrefix, i.isLt]
    have hlast : (playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U (n + 1) hn ⟨n, Nat.lt_succ_self n⟩).2 =
        f ⟨n, hnlt⟩ ((1 - δ) • ogdTraj f δ α U n + δ • clampOpenBall (U ⟨n, hnlt⟩)) := by
      simp only [playPrefix, lt_irrefl, ↓reduceDIte]
      change f ⟨n, hnlt⟩ ((1 - δ) • ogdCenter δ α U n (Nat.le_of_succ_le hn)
          (playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U n (Nat.le_of_succ_le hn)) +
          δ • clampOpenBall (U ⟨n, hnlt⟩)) = _
      rw [hih]
    rw [hpref, hlast, hih]

lemma playAction_ogdPolicy_eq (hd : 1 ≤ d) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1) (α : ℝ)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (U : Fin T → EuclideanSpace ℝ (Fin d)) (t : Fin T) :
    playAction (ogdPolicy d T hd hδ0 hδ1 α) f U t =
      (1 - δ) • ogdTraj f δ α U t.1 + δ • clampOpenBall (U t) := by
  have heq := playAction_eq (ogdPolicy d T hd hδ0 hδ1 α) f U t
  change playAction (ogdPolicy d T hd hδ0 hδ1 α) f U t =
      (1 - δ) • ogdCenter δ α U t.1 t.isLt.le
        (playPrefix (ogdPolicy d T hd hδ0 hδ1 α) f U t.1 t.isLt.le) +
        δ • clampOpenBall (U t) at heq
  rw [heq, ogdCenter_playPrefix_eq hd hδ0 hδ1 α f U t.1 t.isLt.le]

/-- Single-coordinate Fubini & integrability for `Measure.pi (fun _ : Fin T => ballKernelMeasure d)`. -/
lemma integrable_and_integral_piBallKernel_update (hd : 1 ≤ d) (k : Fin T)
    {g : (Fin T → EuclideanSpace ℝ (Fin d)) → ℝ}
    (hg : Integrable g (Measure.pi fun _ : Fin T => ballKernelMeasure d)) :
    Integrable (fun U => ∫ u, g (Function.update U k u) ∂(ballKernelMeasure d))
      (Measure.pi fun _ : Fin T => ballKernelMeasure d) ∧
    ∫ U, g U ∂(Measure.pi fun _ : Fin T => ballKernelMeasure d) =
      ∫ U, (∫ u, g (Function.update U k u) ∂(ballKernelMeasure d))
        ∂(Measure.pi fun _ : Fin T => ballKernelMeasure d) := by
  have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
  let μ : Measure (Fin T → EuclideanSpace ℝ (Fin d)) :=
    Measure.pi fun _ : Fin T => ballKernelMeasure d
  have _ : IsProbabilityMeasure μ := inferInstance
  let μ' : Measure (∀ _ : Fin (T - 1), EuclideanSpace ℝ (Fin d)) :=
    Measure.pi fun _ : Fin (T - 1) => ballKernelMeasure d
  have _ : IsProbabilityMeasure μ' := inferInstance
  cases T with
  | zero => exact Fin.elim0 k
  | succ n =>
    let μn : Measure (Fin (n + 1) → EuclideanSpace ℝ (Fin d)) :=
      Measure.pi fun _ : Fin (n + 1) => ballKernelMeasure d
    let μr : Measure (Fin n → EuclideanSpace ℝ (Fin d)) :=
      Measure.pi fun _ : Fin n => ballKernelMeasure d
    have _ : IsProbabilityMeasure μn := inferInstance
    have _ : IsProbabilityMeasure μr := inferInstance
    have hmp := measurePreserving_piFinSuccAbove (fun _ : Fin (n + 1) => ballKernelMeasure d) k
    let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => EuclideanSpace ℝ (Fin d)) k
    have hg_comp : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
        g (e.symm p)) ((ballKernelMeasure d).prod μr) :=
      (hmp.symm.integrable_comp_emb e.symm.measurableEmbedding).mpr hg
    have hcomp_eq : ∀ (x : EuclideanSpace ℝ (Fin d))
        (w : Fin n → EuclideanSpace ℝ (Fin d)) (u : EuclideanSpace ℝ (Fin d)),
        Function.update (e.symm (x, w)) k u = e.symm (u, w) := by
      intro x w u
      ext j
      by_cases hj : j = k
      · subst hj; simp [e]
      · obtain ⟨i, rfl⟩ := Fin.exists_succAbove_eq hj
        simp [e, Fin.succAbove_ne, Fin.insertNth_apply_succAbove]
    have hinner_eq : ∀ p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)),
        (∫ u, g (Function.update (e.symm p) k u) ∂(ballKernelMeasure d)) =
          ∫ u, g (e.symm (u, p.2)) ∂(ballKernelMeasure d) := fun p => by
      congr 1; ext u; rw [hcomp_eq p.1 p.2 u]
    have hint_r : Integrable (fun w : Fin n → EuclideanSpace ℝ (Fin d) =>
        ∫ u, g (e.symm (u, w)) ∂(ballKernelMeasure d)) μr :=
      hg_comp.integral_prod_right
    have hint_prod : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
        ∫ u, g (Function.update (e.symm p) k u) ∂(ballKernelMeasure d))
        ((ballKernelMeasure d).prod μr) := by
      simp_rw [hinner_eq]
      exact hint_r.comp_snd (ballKernelMeasure d)
    constructor
    · exact (hmp.symm.integrable_comp_emb e.symm.measurableEmbedding).mp hint_prod
    · have hlhs : ∫ U, g U ∂μn =
          ∫ w, (∫ u, g (e.symm (u, w)) ∂(ballKernelMeasure d)) ∂μr := by
        rw [← hmp.symm.integral_comp e.symm.measurableEmbedding g]
        exact MeasureTheory.integral_prod_symm _ hg_comp
      have hrhs : ∫ U, (∫ u, g (Function.update U k u) ∂(ballKernelMeasure d)) ∂μn =
          ∫ w, (∫ u, g (e.symm (u, w)) ∂(ballKernelMeasure d)) ∂μr := by
        rw [← hmp.symm.integral_comp e.symm.measurableEmbedding
          (fun U => ∫ u, g (Function.update U k u) ∂(ballKernelMeasure d))]
        have hcongr : (fun p => ∫ u, g (Function.update (e.symm p) k u) ∂(ballKernelMeasure d)) =
            fun p => ∫ u, g (e.symm (u, p.2)) ∂(ballKernelMeasure d) := funext hinner_eq
        rw [show (∫ p, (fun U => ∫ u, g (Function.update U k u) ∂(ballKernelMeasure d)) (e.symm p)
            ∂((ballKernelMeasure d).prod μr)) =
            ∫ p, (∫ u, g (e.symm (u, p.2)) ∂(ballKernelMeasure d)) ∂((ballKernelMeasure d).prod μr) from
          congrArg (fun F => ∫ p, F p ∂((ballKernelMeasure d).prod μr)) hcongr]
        rw [MeasureTheory.integral_prod_symm _ (hint_r.comp_snd (ballKernelMeasure d))]
        simp only [integral_const, probReal_univ, one_smul]
      rw [hlhs, hrhs]

lemma integrable_ballScore_norm_sq (hd : 1 ≤ d) :
    Integrable (fun u : EuclideanSpace ℝ (Fin d) => ‖ballScore u‖ ^ 2) (ballKernelMeasure d) := by
  rw [ballKernelMeasure, integrable_withDensity_iff
    (continuous_ballKernel.measurable.ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.ball 0 1
  have hB_lt_top : volume B < ⊤ := measure_ball_lt_top
  refine Integrable.mono' (integrable_indicator_iff Metric.isOpen_ball.measurableSet |>.mpr
    (integrableOn_const hB_lt_top.ne (C := 16 * ballKernelConst d)))
    ((measurable_ballScore.norm.pow_const 2).aestronglyMeasurable.mul
      (continuous_ballKernel.measurable.ennreal_ofReal.ennreal_toReal.aestronglyMeasurable)) ?_
  filter_upwards with u
  rw [ENNReal.toReal_ofReal (ballKernel_nonneg hd u), Real.norm_eq_abs,
    abs_of_nonneg (mul_nonneg (sq_nonneg _) (ballKernel_nonneg hd u))]
  by_cases hu : u ∈ B
  · have hlt : ‖u‖ < 1 := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    have hpos : 0 < 1 - ‖u‖ ^ 2 := by nlinarith [norm_nonneg u]
    rw [Set.indicator_of_mem hu]
    unfold ballKernel ballScore
    simp only [hlt, ↓reduceIte, ballKernelRaw_eq_of_lt hlt]
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg (by norm_num) hpos.le)]
    have hid : (4 / (1 - ‖u‖ ^ 2) * ‖u‖) ^ 2 * (ballKernelConst d * (1 - ‖u‖ ^ 2) ^ 2) =
        16 * ballKernelConst d * ‖u‖ ^ 2 := by field_simp [hpos.ne']; ring
    rw [hid]
    have hu2 : ‖u‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg u]
    nlinarith [ballKernelConst_pos hd]
  · have hge : 1 ≤ ‖u‖ := by simpa [B, Metric.mem_ball, dist_zero_right] using hu
    rw [Set.indicator_of_notMem hu, ballKernel, ballKernelRaw_eq_zero_of_ge hge, mul_zero, mul_zero]

/-- Expected regret bound of `ogdPolicy` against any oblivious sequence `f`:
`E[R_T] ≤ 1 / (2 α) + α T V / (2 δ^2) + T δ` with `V = 2 d (d + 4)`. -/
lemma expectedObliviousRegret_ogdPolicy_le (hd : 1 ≤ d) (_hT : 1 ≤ T)
    {δ α : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1) (hα : 0 < α)
    {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsObliviousSeq f) :
    expectedObliviousRegret (ogdPolicy d T hd hδ0 hδ1 α) f ≤
      1 / (2 * α) + α * (T : ℝ) * (2 * (d : ℝ) * ((d : ℝ) + 4)) / (2 * δ ^ 2) + (T : ℝ) * δ := by
  have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
  let μ : Measure (Fin T → EuclideanSpace ℝ (Fin d)) :=
    Measure.pi fun _ : Fin T => ballKernelMeasure d
  have hprob_μ : IsProbabilityMeasure μ := inferInstance
  have hfin_μ : IsFiniteMeasure μ := inferInstance
  let π := ogdPolicy d T hd hδ0 hδ1 α
  set V : ℝ := 2 * (d : ℝ) * ((d : ℝ) + 4)
  have hint_sq_score : Integrable (fun u : EuclideanSpace ℝ (Fin d) => ‖ballScore u‖ ^ 2)
      (ballKernelMeasure d) := integrable_ballScore_norm_sq hd
  have hmeas_act : ∀ t : Fin T, Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => playAction π f U t) := by
    intro t
    have heq : (fun U : Fin T → EuclideanSpace ℝ (Fin d) => playAction π f U t) =
        fun U => (1 - δ) • ogdTraj f δ α U t.1 + δ • clampOpenBall (U t) :=
      funext fun U => playAction_ogdPolicy_eq hd hδ0 hδ1 α f U t
    rw [heq]
    exact ((measurable_ogdTraj (fun s => (hf s).1) δ α t.1).const_smul (1 - δ)).add
      ((measurable_clampOpenBall.comp (measurable_pi_apply t)).const_smul δ)
  have hint_f : ∀ t : Fin T, Integrable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => f t (playAction π f U t)) μ := by
    intro t
    refine Integrable.of_bound ((hf t).1.comp (hmeas_act t)).aestronglyMeasurable 1 ?_
    filter_upwards with U
    have hfbd := (hf t).2.2 _ (playAction_mem π f U t)
    rw [Real.norm_eq_abs, abs_of_nonneg hfbd.1]; exact hfbd.2
  have hfixed : ∀ x ∈ UnitBall d,
      (∫ U, (∑ t : Fin T, f t (playAction π f U t)) ∂μ) - ∑ t : Fin T, f t x ≤
        1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) + (T : ℝ) * δ := by
    intro x hx
    let X : ℕ → (Fin T → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d) :=
      fun n U => ogdTraj f δ α U n
    let G : Fin T → (Fin T → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d) :=
      fun t U => (((1 - δ) / δ) * f t (playAction π f U t)) • ballScore (U t)
    have hstep_path : ∀ (t : Fin T) (U : Fin T → EuclideanSpace ℝ (Fin d)),
        2 * α * inner ℝ (G t U) (X t.1 U - x) ≤
          ‖X t.1 U - x‖ ^ 2 - ‖X (t.1 + 1) U - x‖ ^ 2 + α ^ 2 * ‖G t U‖ ^ 2 := by
      intro t U
      have hnext : X (t.1 + 1) U = projBall (X t.1 U - α • G t U) := by
        dsimp [X, G, ogdTraj]
        split_ifs with hlt
        · rw [playAction_ogdPolicy_eq hd hδ0 hδ1 α f U t]
        · exact absurd t.isLt hlt
      have hproj := norm_projBall_sub_sq_le hx (X t.1 U - α • G t U)
      rw [← hnext] at hproj
      have hexp : ‖X t.1 U - α • G t U - x‖ ^ 2 =
          ‖X t.1 U - x‖ ^ 2 - 2 * α * inner ℝ (G t U) (X t.1 U - x) + α ^ 2 * ‖G t U‖ ^ 2 := by
        have hre : X t.1 U - α • G t U - x = (X t.1 U - x) - α • G t U := by abel
        rw [hre, norm_sub_sq_real, norm_smul, Real.norm_of_nonneg hα.le, mul_pow,
          real_inner_smul_right, real_inner_comm]
        ring
      linarith
    have hint_sq_score_t : ∀ t : Fin T,
        Integrable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => ‖ballScore (U t)‖ ^ 2) μ := fun t =>
      (measurePreserving_eval (fun _ : Fin T => ballKernelMeasure d) t).integrable_comp_of_integrable hint_sq_score
    have hint_G_sq : ∀ t : Fin T, Integrable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => ‖G t U‖ ^ 2) μ := by
      intro t
      have hmeas : Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => ‖G t U‖ ^ 2) :=
        (((measurable_const.mul ((hf t).1.comp (hmeas_act t))).smul
          (measurable_ballScore.comp (measurable_pi_apply t))).norm.pow_const 2)
      refine Integrable.mono' ((hint_sq_score_t t).const_mul (((1 - δ) / δ) ^ 2))
        hmeas.aestronglyMeasurable ?_
      filter_upwards with U
      have hfbd := (hf t).2.2 _ (playAction_mem π f U t)
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      dsimp [G]
      rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hfbd.1), mul_pow]
      have h1 : (((1 - δ) / δ) * f t (playAction π f U t)) ^ 2 ≤ ((1 - δ) / δ) ^ 2 := by
        rw [mul_pow]
        exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [hfbd.1, hfbd.2])
      exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    have hint_inner : ∀ t : Fin T, Integrable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => inner ℝ (G t U) (X t.1 U - x)) μ := by
      intro t
      have hmeas : Measurable (fun U : Fin T → EuclideanSpace ℝ (Fin d) => inner ℝ (G t U) (X t.1 U - x)) :=
        continuous_inner.measurable.comp
          ((((measurable_const.mul ((hf t).1.comp (hmeas_act t))).smul
            (measurable_ballScore.comp (measurable_pi_apply t)))).prodMk
            ((measurable_ogdTraj (fun s => (hf s).1) δ α t.1).sub measurable_const))
      refine Integrable.mono' (((integrable_const (1 : ℝ)).add (hint_G_sq t)).const_mul 2)
        hmeas.aestronglyMeasurable ?_
      filter_upwards with U
      have hXle : ‖X t.1 U - x‖ ≤ 2 := by
        calc ‖X t.1 U - x‖ ≤ ‖X t.1 U‖ + ‖x‖ := norm_sub_le _ _
          _ ≤ 1 + 1 := add_le_add (mem_unitBall_iff.mp (ogdTraj_mem f δ α U t.1)) (mem_unitBall_iff.mp hx)
          _ = 2 := by norm_num
      rw [Real.norm_eq_abs]
      calc |inner ℝ (G t U) (X t.1 U - x)|
          ≤ ‖G t U‖ * ‖X t.1 U - x‖ := abs_real_inner_le_norm _ _
        _ ≤ ‖G t U‖ * 2 := mul_le_mul_of_nonneg_left hXle (norm_nonneg _)
        _ ≤ 2 * (1 + ‖G t U‖ ^ 2) := by nlinarith [sq_nonneg (‖G t U‖ - 1)]
    have hint_dist : ∀ n : ℕ, Integrable (fun U => ‖X n U - x‖ ^ 2) μ := by
      intro n
      refine Integrable.of_bound
        (((measurable_ogdTraj (fun s => (hf s).1) δ α n).sub measurable_const).norm.pow_const 2).aestronglyMeasurable
        4 ?_
      filter_upwards with U
      have hXle : ‖X n U - x‖ ≤ 2 := by
        calc ‖X n U - x‖ ≤ ‖X n U‖ + ‖x‖ := norm_sub_le _ _
          _ ≤ 1 + 1 := add_le_add (mem_unitBall_iff.mp (ogdTraj_mem f δ α U n)) (mem_unitBall_iff.mp hx)
          _ = 2 := by norm_num
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [norm_nonneg (X n U - x)]
    have hE_G_sq : ∀ t : Fin T, ∫ U, ‖G t U‖ ^ 2 ∂μ ≤ V / δ ^ 2 := by
      intro t
      have hle_pt : ∀ U, ‖G t U‖ ^ 2 ≤ ((1 - δ) / δ) ^ 2 * ‖ballScore (U t)‖ ^ 2 := by
        intro U
        have hfbd := (hf t).2.2 _ (playAction_mem π f U t)
        dsimp [G]
        rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hfbd.1), mul_pow]
        have h1 : (((1 - δ) / δ) * f t (playAction π f U t)) ^ 2 ≤ ((1 - δ) / δ) ^ 2 := by
          rw [mul_pow]
          exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [hfbd.1, hfbd.2])
        exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
      have hmp := measurePreserving_eval (fun _ : Fin T => ballKernelMeasure d) t
      have hE_sc : ∫ U, ‖ballScore (U t)‖ ^ 2 ∂μ = V := by
        have hmap : μ.map (Function.eval t) = ballKernelMeasure d := hmp.map_eq
        have heq := MeasureTheory.integral_map (μ := μ) (measurable_pi_apply t).aemeasurable
          (measurable_ballScore.norm.pow_const 2).aestronglyMeasurable
        rw [hmap] at heq
        rw [← heq]
        exact integral_norm_sq_ballScore hd
      calc ∫ U, ‖G t U‖ ^ 2 ∂μ
          ≤ ∫ U, ((1 - δ) / δ) ^ 2 * ‖ballScore (U t)‖ ^ 2 ∂μ :=
            integral_mono (hint_G_sq t) ((hint_sq_score_t t).const_mul _) hle_pt
        _ = ((1 - δ) / δ) ^ 2 * V := by rw [integral_const_mul, hE_sc]
        _ ≤ (1 / δ) ^ 2 * V := by
            have h1 : ((1 - δ) / δ) ^ 2 ≤ (1 / δ) ^ 2 := by
              have hle : (1 - δ) / δ ≤ 1 / δ := div_le_div_of_nonneg_right (by linarith) hδ0.le
              nlinarith [div_nonneg (by linarith : 0 ≤ 1 - δ) hδ0.le]
            exact mul_le_mul_of_nonneg_right h1 (by positivity)
        _ = V / δ ^ 2 := by ring
    have hE_supp : ∀ t : Fin T,
        ∫ U, f t (playAction π f U t) ∂μ - (f t x + δ) ≤
          ∫ U, inner ℝ (G t U) (X t.1 U - x) ∂μ := by
      intro t
      have ⟨hint_f_upd, heq_f_upd⟩ := integrable_and_integral_piBallKernel_update hd t (hint_f t)
      have ⟨hint_g_upd, heq_g_upd⟩ := integrable_and_integral_piBallKernel_update hd t (hint_inner t)
      have hinner_f : ∀ U : Fin T → EuclideanSpace ℝ (Fin d),
          ∫ u, f t (playAction π f (Function.update U t u) t) ∂(ballKernelMeasure d) =
            ballSmooth (f t) δ (X t.1 U) := by
        intro U
        refine integral_congr_ae ?_
        filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
        rw [playAction_ogdPolicy_eq hd hδ0 hδ1 α f (Function.update U t u) t,
          Function.update_self, ogdTraj_congr_lt f δ α t.1
            (fun i hi => Function.update_of_ne (Fin.ne_of_lt hi) u U)]
        simp [clampOpenBall, hu, X]
      have hinner_g : ∀ U : Fin T → EuclideanSpace ℝ (Fin d),
          ∫ u, inner ℝ (G t (Function.update U t u)) (X t.1 (Function.update U t u) - x) ∂(ballKernelMeasure d) =
            inner ℝ (ballSmoothGrad (f t) δ (X t.1 U)) (X t.1 U - x) := by
        intro U
        have hX_inv : ∀ u, ogdTraj f δ α (Function.update U t u) t.1 = ogdTraj f δ α U t.1 := fun u =>
          ogdTraj_congr_lt f δ α t.1
            (fun i hi => Function.update_of_ne (Fin.ne_of_lt hi) u U)
        have hG_eq : ∀ᵐ u ∂(ballKernelMeasure d),
            inner ℝ (G t (Function.update U t u)) (X t.1 (Function.update U t u) - x) =
              inner ℝ ((((1 - δ) / δ) * f t ((1 - δ) • X t.1 U + δ • u)) • ballScore u) (X t.1 U - x) := by
          filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
          dsimp [G, X]
          rw [playAction_ogdPolicy_eq hd hδ0 hδ1 α f (Function.update U t u) t,
            Function.update_self, hX_inv u]
          simp [clampOpenBall, hu]
        rw [integral_congr_ae hG_eq]
        have hint_u : Integrable (fun u : EuclideanSpace ℝ (Fin d) =>
            (((1 - δ) / δ) * f t ((1 - δ) • X t.1 U + δ • u)) • ballScore u) (ballKernelMeasure d) := by
          have hmeas_u : Measurable (fun u : EuclideanSpace ℝ (Fin d) =>
              (((1 - δ) / δ) * f t ((1 - δ) • X t.1 U + δ • u)) • ballScore u) :=
            (measurable_const.mul ((hf t).1.comp (continuous_const.add (continuous_id.const_smul δ)).measurable)).smul measurable_ballScore
          refine Integrable.mono' (((integrable_const (1 : ℝ)).add hint_sq_score).const_mul ((1 - δ) / δ))
            hmeas_u.aestronglyMeasurable ?_
          filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
          have hmem : (1 - δ) • X t.1 U + δ • u ∈ UnitBall d :=
            convex_unitBall (ogdTraj_mem f δ α U t.1) (mem_unitBall_iff.mpr hu.le)
              (by linarith) hδ0.le (by ring)
          have hfbd := (hf t).2.2 _ hmem
          rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hfbd.1)]
          have h1 : ‖ballScore u‖ ≤ 1 + ‖ballScore u‖ ^ 2 := by nlinarith [sq_nonneg (‖ballScore u‖ - 1)]
          have h2 : ((1 - δ) / δ) * f t ((1 - δ) • X t.1 U + δ • u) ≤ (1 - δ) / δ :=
            mul_le_of_le_one_right (div_nonneg (by linarith) hδ0.le) hfbd.2
          exact mul_le_mul h2 h1 (norm_nonneg _) (div_nonneg (by linarith) hδ0.le)
        exact ((innerSL ℝ).flip (X t.1 U - x)).integral_comp_comm hint_u
      rw [heq_f_upd, heq_g_upd]
      have hconst : f t x + δ = ∫ _U, (f t x + δ) ∂μ := by simp
      rw [hconst, ← integral_sub hint_f_upd (integrable_const _)]
      refine integral_mono (hint_f_upd.sub (integrable_const _)) hint_g_upd fun U => ?_
      rw [hinner_f U, hinner_g U]
      have h1 := ballSmooth_le_add_delta hd (hf t) hδ0 hδ1 hx
      have h2 := ballSmooth_supporting_ineq hd (hf t) hδ0 hδ1 (ogdTraj_mem f δ α U t.1) hx
      linarith
    -- Step 4: Integrate `hstep_path` and telescope over `t : Fin T`.
    have hstep_E : ∀ t : Fin T,
        2 * α * (∫ U, f t (playAction π f U t) ∂μ - (f t x + δ)) ≤
          (∫ U, ‖X t.1 U - x‖ ^ 2 ∂μ - ∫ U, ‖X (t.1 + 1) U - x‖ ^ 2 ∂μ) +
            α ^ 2 * (V / δ ^ 2) := by
      intro t
      have h1 : 2 * α * ∫ U, inner ℝ (G t U) (X t.1 U - x) ∂μ ≤
          (∫ U, ‖X t.1 U - x‖ ^ 2 ∂μ - ∫ U, ‖X (t.1 + 1) U - x‖ ^ 2 ∂μ) +
            α ^ 2 * ∫ U, ‖G t U‖ ^ 2 ∂μ := by
        have hsub : Integrable (fun U => ‖X t.1 U - x‖ ^ 2 - ‖X (t.1 + 1) U - x‖ ^ 2) μ :=
          (hint_dist t.1).sub (hint_dist (t.1 + 1))
        rw [← integral_const_mul, ← integral_sub (hint_dist t.1) (hint_dist (t.1 + 1)),
          ← integral_const_mul, ← integral_add hsub ((hint_G_sq t).const_mul _)]
        exact integral_mono ((hint_inner t).const_mul _)
          (hsub.add ((hint_G_sq t).const_mul _)) (hstep_path t)
      have h2 := mul_le_mul_of_nonneg_left (hE_supp t) (by linarith : 0 ≤ 2 * α)
      have h3 := mul_le_mul_of_nonneg_left (hE_G_sq t) (sq_nonneg α)
      linarith
    have hsum := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin T))) fun t _ => hstep_E t
    rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← integral_finsetSum Finset.univ (fun t _ => hint_f t),
      Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    -- Telescope `∑ t : Fin T, (D t - D (t + 1)) = D 0 - D T ≤ 1`.
    have htele : ∑ t : Fin T, (∫ U, ‖X t.1 U - x‖ ^ 2 ∂μ - ∫ U, ‖X (t.1 + 1) U - x‖ ^ 2 ∂μ) ≤ 1 := by
      rw [Fin.sum_univ_eq_sum_range (fun k => ∫ U, ‖X k U - x‖ ^ 2 ∂μ - ∫ U, ‖X (k + 1) U - x‖ ^ 2 ∂μ),
        Finset.sum_range_sub']
      have hD0 : ∫ U, ‖X 0 U - x‖ ^ 2 ∂μ ≤ 1 := by
        have hpt : ∀ U, ‖X 0 U - x‖ ^ 2 = ‖x‖ ^ 2 := fun U => by simp [X, ogdTraj]
        simp_rw [hpt, integral_const, probReal_univ, one_smul]
        have hx1 : ‖x‖ ≤ 1 := mem_unitBall_iff.mp hx
        nlinarith [norm_nonneg x]
      have hDT : 0 ≤ ∫ U, ‖X T U - x‖ ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
      linarith
    have h2α_pos : 0 < 2 * α := by linarith
    have hdiv := (le_div_iff₀' h2α_pos).mpr (by linarith :
      2 * α * ((∫ U, ∑ t : Fin T, f t (playAction π f U t) ∂μ) - (∑ t : Fin T, f t x + (T : ℝ) * δ)) ≤
        1 + (T : ℝ) * (α ^ 2 * (V / δ ^ 2)))
    have hrhs_eq : (1 + (T : ℝ) * (α ^ 2 * (V / δ ^ 2))) / (2 * α) =
        1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) := by
      field_simp [hα.ne', hδ0.ne']
    linarith
  -- Pass to `⨅ x : UnitBall d, ∑ t, f t x.1`.
  have hinf_le : (∫ U, (∑ t : Fin T, f t (playAction π f U t)) ∂μ) -
        (1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) + (T : ℝ) * δ) ≤
      ⨅ x : UnitBall d, ∑ t : Fin T, f t x.1 := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    refine le_ciInf fun x => ?_
    linarith [hfixed x.1 x.2]
  have hreg_split : expectedObliviousRegret π f =
      (∫ U, (∑ t : Fin T, f t (playAction π f U t)) ∂μ) - ⨅ x : UnitBall d, ∑ t : Fin T, f t x.1 := by
    unfold expectedObliviousRegret staticRegret
    change ∫ U, ((∑ t : Fin T, f t (playAction π f U t)) - ⨅ x : UnitBall d, ∑ t : Fin T, f t x.1) ∂μ = _
    rw [integral_sub (integrable_finsetSum Finset.univ fun t _ => hint_f t) (integrable_const _)]
    simp
  rw [hreg_split]
  linarith

/-- **Theorem 3 (Short horizons, Eq. (6))**: For every `d, T ≥ 1`,
`A_d(T) ≤ min {T, 4 √d T^{3/4}}`. -/
theorem thm_short {d T : ℕ} (hd : 1 ≤ d) (hT : 1 ≤ T) :
    adversarialMinimax d T ≤ min (T : ℝ) (4 * Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) := by
  apply le_min (adversarialMinimax_le_T d T)
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  set V : ℝ := 2 * (d : ℝ) * ((d : ℝ) + 4)
  have hV_pos : 0 < V := by positivity
  have hV_le : V ≤ 10 * (d : ℝ) ^ 2 := two_mul_d_mul_add_four_le hd
  have hV_rpow : 2 * V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) ≤
      4 * Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
    have hV14 : V ^ ((1 : ℝ) / 4) ≤ 2 * Real.sqrt (d : ℝ) := by
      have h4 : (V ^ ((1 : ℝ) / 4)) ^ 4 ≤ (2 * Real.sqrt (d : ℝ)) ^ 4 := by
        rw [← Real.rpow_natCast (V ^ ((1 : ℝ) / 4)) 4, ← Real.rpow_mul hV_pos.le,
          show ((1 : ℝ) / 4) * ((4 : ℕ) : ℝ) = 1 by norm_num, Real.rpow_one,
          mul_pow, show (Real.sqrt (d : ℝ)) ^ 4 = ((Real.sqrt (d : ℝ)) ^ 2) ^ 2 by ring,
          Real.sq_sqrt hd_pos.le]
        linarith
      have hsq : (V ^ ((1 : ℝ) / 4)) ^ 2 ≤ (2 * Real.sqrt (d : ℝ)) ^ 2 := by
        have h4' : ((V ^ ((1 : ℝ) / 4)) ^ 2) ^ 2 ≤ ((2 * Real.sqrt (d : ℝ)) ^ 2) ^ 2 := by
          linarith [show ((V ^ ((1 : ℝ) / 4)) ^ 2) ^ 2 = (V ^ ((1 : ℝ) / 4)) ^ 4 by ring,
            show ((2 * Real.sqrt (d : ℝ)) ^ 2) ^ 2 = (2 * Real.sqrt (d : ℝ)) ^ 4 by ring]
        nlinarith [sq_nonneg (V ^ ((1 : ℝ) / 4)), sq_nonneg (2 * Real.sqrt (d : ℝ))]
      nlinarith [Real.rpow_nonneg hV_pos.le ((1 : ℝ) / 4), Real.sqrt_nonneg (d : ℝ)]
    have hmul := mul_le_mul_of_nonneg_right hV14 (Real.rpow_nonneg hT_pos.le ((3 : ℝ) / 4))
    linarith
  by_cases hVT : V < (T : ℝ)
  · set δ : ℝ := (V / (T : ℝ)) ^ ((1 : ℝ) / 4)
    have hδ0 : 0 < δ := Real.rpow_pos_of_pos (div_pos hV_pos hT_pos) _
    have hδ1 : δ < 1 := Real.rpow_lt_one (div_nonneg hV_pos.le hT_pos.le) ((div_lt_one hT_pos).mpr hVT)
      (by norm_num)
    set α : ℝ := δ / Real.sqrt ((T : ℝ) * V)
    have hα : 0 < α := div_pos hδ0 (Real.sqrt_pos.mpr (mul_pos hT_pos hV_pos))
    have hreg : ∀ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f },
        expectedObliviousRegret (ogdPolicy d T hd hδ0 hδ1 α) f.1 ≤
          2 * V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
      intro f
      have h1 := expectedObliviousRegret_ogdPolicy_le hd hT hδ0 hδ1 hα f.2
      have hbal : 1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) + (T : ℝ) * δ =
          2 * V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
        have hpart1 : 1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) =
            Real.sqrt ((T : ℝ) * V) / δ := by
          dsimp [α]
          have hsq : Real.sqrt ((T : ℝ) * V) ^ 2 = (T : ℝ) * V := Real.sq_sqrt (mul_nonneg hT_pos.le hV_pos.le)
          have hne : Real.sqrt ((T : ℝ) * V) ≠ 0 := (Real.sqrt_pos.mpr (mul_pos hT_pos hV_pos)).ne'
          field_simp [hδ0.ne', hne]
          nlinarith
        have hpart2 : (T : ℝ) * δ = V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
          dsimp [δ]
          rw [Real.div_rpow hV_pos.le hT_pos.le,
            show (T : ℝ) * (V ^ ((1 : ℝ) / 4) / (T : ℝ) ^ ((1 : ℝ) / 4)) =
              V ^ ((1 : ℝ) / 4) * ((T : ℝ) / (T : ℝ) ^ ((1 : ℝ) / 4)) by ring]
          congr 1
          rw [show (T : ℝ) / (T : ℝ) ^ ((1 : ℝ) / 4) = (T : ℝ) ^ (1 : ℝ) / (T : ℝ) ^ ((1 : ℝ) / 4) by
            rw [Real.rpow_one], ← Real.rpow_sub hT_pos]
          norm_num
        have hpart3 : Real.sqrt ((T : ℝ) * V) / δ = V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
          dsimp [δ]
          rw [Real.sqrt_mul hT_pos.le, Real.sqrt_eq_rpow, Real.sqrt_eq_rpow,
            Real.div_rpow hV_pos.le hT_pos.le]
          have hneV : V ^ ((1 : ℝ) / 4) ≠ 0 := (Real.rpow_pos_of_pos hV_pos _).ne'
          have hneT : (T : ℝ) ^ ((1 : ℝ) / 4) ≠ 0 := (Real.rpow_pos_of_pos hT_pos _).ne'
          have hVsplit : V ^ ((1 : ℝ) / 2) = V ^ ((1 : ℝ) / 4) * V ^ ((1 : ℝ) / 4) := by
            rw [← Real.rpow_add hV_pos]; norm_num
          have hTsplit : (T : ℝ) ^ ((1 : ℝ) / 2) * (T : ℝ) ^ ((1 : ℝ) / 4) = (T : ℝ) ^ ((3 : ℝ) / 4) := by
            rw [← Real.rpow_add hT_pos]; norm_num
          rw [hVsplit, div_div_eq_mul_div,
            show (T : ℝ) ^ ((1 : ℝ) / 2) * (V ^ ((1 : ℝ) / 4) * V ^ ((1 : ℝ) / 4)) * (T : ℝ) ^ ((1 : ℝ) / 4) /
                V ^ ((1 : ℝ) / 4) =
              V ^ ((1 : ℝ) / 4) * ((T : ℝ) ^ ((1 : ℝ) / 2) * (T : ℝ) ^ ((1 : ℝ) / 4)) *
                (V ^ ((1 : ℝ) / 4) / V ^ ((1 : ℝ) / 4)) by ring,
            div_self hneV, mul_one, hTsplit]
        linarith
      linarith
    have hsup : (⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f },
          expectedObliviousRegret (ogdPolicy d T hd hδ0 hδ1 α) f.1) ≤
        2 * V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
      have : Nonempty { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f } :=
        ⟨⟨fun _ _ => 0, fun _ => ⟨measurable_const, convexOn_const _ convex_unitBall, fun _ _ => by norm_num⟩⟩⟩
      exact ciSup_le hreg
    have hmin_le : adversarialMinimax d T ≤
        ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f },
          expectedObliviousRegret (ogdPolicy d T hd hδ0 hδ1 α) f.1 := by
      unfold adversarialMinimax
      refine ciInf_le ⟨0, ?_⟩ (ogdPolicy d T hd hδ0 hδ1 α)
      rintro _ ⟨π', rfl⟩
      have h0 : IsObliviousSeq (fun (_ : Fin T) (_ : EuclideanSpace ℝ (Fin d)) => (0 : ℝ)) :=
        fun _ => ⟨measurable_const, convexOn_const _ convex_unitBall, fun _ _ => by norm_num⟩
      have hbdd : BddAbove (Set.range fun f : { f // IsObliviousSeq f } => expectedObliviousRegret π' f.1) :=
        ⟨(T : ℝ), by rintro _ ⟨f, rfl⟩; exact (expectedObliviousRegret_bounds π' f.2).2⟩
      have := le_ciSup hbdd ⟨fun _ _ => 0, h0⟩
      simpa [expectedObliviousRegret_zero] using this
    exact le_trans (le_trans hmin_le hsup) hV_rpow
  · -- `T ≤ V`: trivial bound `A_d(T) ≤ T ≤ V^{1/4} T^{3/4} ≤ 4 √d T^{3/4}`.
    push Not at hVT
    have hT_le : (T : ℝ) ≤ 2 * V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
      have h1 : (T : ℝ) ^ ((1 : ℝ) / 4) ≤ V ^ ((1 : ℝ) / 4) :=
        Real.rpow_le_rpow hT_pos.le hVT (by norm_num)
      have h2 : (T : ℝ) = (T : ℝ) ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) := by
        rw [← Real.rpow_add hT_pos]; norm_num
      have h3 : (T : ℝ) ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) ≤
          V ^ ((1 : ℝ) / 4) * (T : ℝ) ^ ((3 : ℝ) / 4) :=
        mul_le_mul_of_nonneg_right h1 (Real.rpow_nonneg hT_pos.le _)
      nlinarith [Real.rpow_nonneg hV_pos.le ((1 : ℝ) / 4), Real.rpow_nonneg hT_pos.le ((3 : ℝ) / 4)]
    exact le_trans (adversarialMinimax_le_T d T) (le_trans hT_le hV_rpow)

theorem thm_short_restricted {d T : ℕ} (hd : 1 ≤ d) (hT : 1 ≤ T) :
    adversarialMinimaxRestricted d T ≤
      min (T : ℝ) (4 * Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) :=
  le_trans (adversarialMinimaxRestricted_le_adversarialMinimax d T) (thm_short hd hT)

lemma log_two_mul_le_sqrt {d : ℕ} (hd : 4096 ≤ d) :
    Real.log (2 * (d : ℝ)) ≤ Real.sqrt (d : ℝ) := by
  have hd_ge : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := by linarith
  have hsd_ge : (64 : ℝ) ≤ Real.sqrt (d : ℝ) := by
    have : (64 : ℝ) ^ 2 = 4096 := by norm_num
    nlinarith [Real.sq_sqrt hd_pos.le, Real.sqrt_nonneg (d : ℝ)]
  have hfac : 2 * (d : ℝ) = (2 : ℝ) ^ 13 * (Real.sqrt (d : ℝ) / 64) ^ 2 := by
    rw [div_pow, Real.sq_sqrt hd_pos.le]; ring
  rw [hfac, Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow]
  have h1 : (13 : ℝ) * Real.log 2 ≤ 39 / 4 := by linarith [log_two_le_three_fourths]
  have h2 : Real.log (Real.sqrt (d : ℝ) / 64) ≤ Real.sqrt (d : ℝ) / 64 - 1 :=
    Real.log_le_sub_one_of_pos (by positivity)
  push_cast
  linarith

/-- **Theorem 3 (Consequence 1 — Exact `d^{11/4}` order at `T = d^3`)**:
`A_d(d^3) = Θ(d^{11/4})` (both unrestricted and under the `1/8`-Lipschitz common-minimizer restriction). -/
theorem thm_short_d3_order :
    ∃ c₁ c₂ : ℝ, 0 < c₁ ∧ 0 < c₂ ∧ ∀ d : ℕ, 4096 ≤ d →
      c₁ * (d : ℝ) ^ ((11 : ℝ) / 4) ≤ adversarialMinimaxRestricted d (d ^ 3) ∧
      adversarialMinimaxRestricted d (d ^ 3) ≤ adversarialMinimax d (d ^ 3) ∧
      adversarialMinimax d (d ^ 3) ≤ c₂ * (d : ℝ) ^ ((11 : ℝ) / 4) := by
  refine ⟨(1 / 10000 : ℝ) / (12 * Real.sqrt 128), 4, by positivity, by norm_num, fun d hd => ?_⟩
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by
    have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    linarith
  have hT1 : 1 ≤ d ^ 3 := Nat.one_le_pow 3 d (by omega)
  have hmid : Real.sqrt (d : ℝ) * ((d ^ 3 : ℕ) : ℝ) ^ ((3 : ℝ) / 4) = (d : ℝ) ^ ((11 : ℝ) / 4) := by
    push_cast
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast (d : ℝ) 3, ← Real.rpow_mul hd_pos.le,
      ← Real.rpow_add hd_pos]
    congr 1; norm_num
  have h1 : ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) * (d : ℝ) ^ ((11 : ℝ) / 4) ≤
      adversarialMinimaxRestricted d (d ^ 3) := by
    have hall := (thm_all (T := d ^ 3) hd hT1).1
    have hmin_eq : min ((d ^ 3 : ℕ) : ℝ)
        (min (Real.sqrt (d : ℝ) * ((d ^ 3 : ℕ) : ℝ) ^ ((3 : ℝ) / 4))
          ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) =
        (d : ℝ) ^ ((11 : ℝ) / 4) := by
      rw [hmid]
      have hle1 : (d : ℝ) ^ ((11 : ℝ) / 4) ≤ ((d ^ 3 : ℕ) : ℝ) := by
        push_cast
        rw [← Real.rpow_natCast (d : ℝ) 3]
        exact Real.rpow_le_rpow_of_exponent_le hd_ge1 (by norm_num)
      have hle2 : (d : ℝ) ^ ((11 : ℝ) / 4) ≤
          (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))) := by
        have hlog_pos : 0 < Real.log (2 * (d : ℝ)) := lt_of_lt_of_le zero_lt_one (one_le_log_two_mul hd)
        rw [le_div_iff₀ (Real.sqrt_pos.mpr hlog_pos)]
        have hnum : (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ) = (d : ℝ) ^ (3 : ℝ) := by
          push_cast
          rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast (d : ℝ) 3, ← Real.rpow_mul hd_pos.le,
            ← Real.rpow_add hd_pos]
          congr 1; norm_num
        rw [hnum]
        have hsqrt_log : Real.sqrt (Real.log (2 * (d : ℝ))) ≤ (d : ℝ) ^ ((1 : ℝ) / 4) := by
          have h1 := Real.sqrt_le_sqrt (log_two_mul_le_sqrt hd)
          have h2 : Real.sqrt (Real.sqrt (d : ℝ)) = (d : ℝ) ^ ((1 : ℝ) / 4) := by
            rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, ← Real.rpow_mul hd_pos.le]; norm_num
          linarith
        calc (d : ℝ) ^ ((11 : ℝ) / 4) * Real.sqrt (Real.log (2 * (d : ℝ)))
            ≤ (d : ℝ) ^ ((11 : ℝ) / 4) * (d : ℝ) ^ ((1 : ℝ) / 4) :=
              mul_le_mul_of_nonneg_left hsqrt_log (Real.rpow_nonneg hd_pos.le _)
          _ = (d : ℝ) ^ (3 : ℝ) := by rw [← Real.rpow_add hd_pos]; norm_num
      rw [min_eq_left hle2, min_eq_right hle1]
    rw [hmin_eq] at hall
    exact hall
  have h3 : adversarialMinimax d (d ^ 3) ≤ 4 * (d : ℝ) ^ ((11 : ℝ) / 4) := by
    have hup := le_trans (thm_short (by omega : 1 ≤ d) hT1) (min_le_right _ _)
    rw [mul_assoc, hmid] at hup
    exact hup
  exact ⟨h1, adversarialMinimaxRestricted_le_adversarialMinimax d (d ^ 3), h3⟩

/-- **Theorem 3 (Consequence 2 — `A_d(d^3) = o(d^{3/2} √(d^3))`)**:
Both `adversarialMinimax d (d^3) / (d^{3/2} √(d^3))` and
`adversarialMinimaxRestricted d (d^3) / (d^{3/2} √(d^3))` converge to `0` as `d → ∞`. -/
theorem thm_short_d3_little_o :
    Tendsto (fun d : ℕ => adversarialMinimax d (d ^ 3) /
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (𝓝 0) ∧
    Tendsto (fun d : ℕ => adversarialMinimaxRestricted d (d ^ 3) /
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (𝓝 0) := by
  have hupper_tendsto : Tendsto (fun d : ℕ => (4 : ℝ) * (d : ℝ) ^ (-(1 / 4 : ℝ))) atTop (𝓝 0) := by
    have h1 : Tendsto (fun x : ℝ => x ^ (-(1 / 4 : ℝ))) atTop (𝓝 0) :=
      tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 1 / 4)
    have h2 : Tendsto (fun d : ℕ => (d : ℝ) ^ (-(1 / 4 : ℝ))) atTop (𝓝 0) :=
      h1.comp tendsto_natCast_atTop_atTop
    simpa using h2.const_mul 4
  have hmain : Tendsto (fun d : ℕ => adversarialMinimax d (d ^ 3) /
      ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ hupper_tendsto
    · filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
      have hpos : 0 ≤ (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ) := by positivity
      have hlb : 0 ≤ adversarialMinimax d (d ^ 3) := by
        obtain ⟨c₁, _, hc₁, _, hord⟩ := thm_short_d3_order
        have ho := hord d hd
        exact le_trans (mul_nonneg hc₁.le (Real.rpow_nonneg (Nat.cast_nonneg d) _)) (le_trans ho.1 ho.2.1)
      exact div_nonneg hlb hpos
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℕ)] with d hd
      have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
      have hT1 : 1 ≤ d ^ 3 := Nat.one_le_pow 3 d (by omega)
      have hup := le_trans (thm_short hd hT1) (min_le_right _ _)
      have hmid : Real.sqrt (d : ℝ) * ((d ^ 3 : ℕ) : ℝ) ^ ((3 : ℝ) / 4) = (d : ℝ) ^ ((11 : ℝ) / 4) := by
        push_cast
        rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast (d : ℝ) 3, ← Real.rpow_mul hd_pos.le,
          ← Real.rpow_add hd_pos]; congr 1; norm_num
      have hden : (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ) = (d : ℝ) ^ (3 : ℝ) := by
        push_cast
        rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast (d : ℝ) 3, ← Real.rpow_mul hd_pos.le,
          ← Real.rpow_add hd_pos]; congr 1; norm_num
      rw [mul_assoc, hmid] at hup
      rw [hden]
      calc adversarialMinimax d (d ^ 3) / (d : ℝ) ^ (3 : ℝ)
          ≤ (4 * (d : ℝ) ^ ((11 : ℝ) / 4)) / (d : ℝ) ^ (3 : ℝ) :=
            div_le_div_of_nonneg_right hup (Real.rpow_nonneg hd_pos.le _)
        _ = 4 * ((d : ℝ) ^ ((11 : ℝ) / 4) / (d : ℝ) ^ (3 : ℝ)) := by ring
        _ = 4 * (d : ℝ) ^ (-(1 / 4 : ℝ)) := by
            congr 1; rw [← Real.rpow_sub hd_pos]; norm_num
  have hres : Tendsto (fun d : ℕ => adversarialMinimaxRestricted d (d ^ 3) /
      ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ hmain
    · filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
      obtain ⟨c₁, _, hc₁, _, hord⟩ := thm_short_d3_order
      exact div_nonneg (le_trans (mul_nonneg hc₁.le (Real.rpow_nonneg (Nat.cast_nonneg d) _)) (hord d hd).1)
        (by positivity)
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℕ)] with d _
      exact div_le_div_of_nonneg_right (adversarialMinimaxRestricted_le_adversarialMinimax d (d ^ 3))
        (by positivity)
  exact ⟨hmain, hres⟩

end OnePointOGD

section ShortHorizonScalarOracle

variable {d T : ℕ}

/-- Recursive OGD center computed from `StepPolicy` history `(preCoin_i, Z_i, postCoin_i)_{i < n}`. -/
noncomputable def ogdStepCenter (δ α : ℝ) :
    ∀ (n : ℕ), (Fin n → EuclideanSpace ℝ (Fin d) × ℝ × Unit) → EuclideanSpace ℝ (Fin d)
  | 0, _ => 0
  | n + 1, h =>
    let prev := ogdStepCenter δ α n (fun i => h ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
    let cur := h ⟨n, Nat.lt_succ_self n⟩
    let g := (((1 - δ) / δ) * cur.2.1) • ballScore cur.1
    projBall (prev - α • g)

lemma ogdStepCenter_mem (δ α : ℝ) :
    ∀ (n : ℕ) (h : Fin n → EuclideanSpace ℝ (Fin d) × ℝ × Unit),
      ogdStepCenter δ α n h ∈ UnitBall d
  | 0, _ => zero_mem_unitBall
  | _ + 1, _ => projBall_mem _

lemma measurable_ogdStepCenter (δ α : ℝ) :
    ∀ (n : ℕ), Measurable (ogdStepCenter (d := d) δ α n)
  | 0 => measurable_const
  | n + 1 => by
    have hprev : Measurable (fun h : Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ × Unit =>
        ogdStepCenter δ α n (fun i => h ⟨i.1, Nat.lt_succ_of_lt i.2⟩)) :=
      (measurable_ogdStepCenter δ α n).comp
        (measurable_pi_iff.mpr fun i => measurable_pi_apply (⟨i.1, Nat.lt_succ_of_lt i.2⟩ : Fin (n + 1)))
    have hcur_u : Measurable (fun h : Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ × Unit =>
        (h ⟨n, Nat.lt_succ_self n⟩).1) :=
      measurable_fst.comp (measurable_pi_apply _)
    have hcur_z : Measurable (fun h : Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ × Unit =>
        (h ⟨n, Nat.lt_succ_self n⟩).2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_pi_apply _))
    have hg : Measurable (fun h : Fin (n + 1) → EuclideanSpace ℝ (Fin d) × ℝ × Unit =>
        ((((1 - δ) / δ) * (h ⟨n, Nat.lt_succ_self n⟩).2.1) • ballScore (h ⟨n, Nat.lt_succ_self n⟩).1)) :=
      (measurable_const.mul hcur_z).smul (measurable_ballScore.comp hcur_u)
    exact measurable_projBall.comp (hprev.sub (hg.const_smul α))

/-- One-point smoothed OGD as a `StepPolicy d T` (for the scalar oracle model in Theorem 4 / Lemma 11). -/
noncomputable def ogdStepPolicy (d T : ℕ) (hd : 1 ≤ d) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1)
    (α : ℝ) : StepPolicy d T where
  PreCoin := fun _ => EuclideanSpace ℝ (Fin d)
  measPre := fun _ => inferInstance
  preLaw := fun _ => ballKernelMeasure d
  preIsProb := fun _ => isProbabilityMeasure_ballKernelMeasure hd
  PostCoin := fun _ => Unit
  measPost := fun _ => inferInstance
  postLaw := fun _ => Measure.dirac ()
  postIsProb := fun _ => inferInstance
  stepChoose := fun t h u =>
    (1 - δ) • ogdStepCenter δ α t.1 (fun i => h i) + δ • clampOpenBall u
  stepChoose_mem := fun t h u =>
    convex_unitBall (ogdStepCenter_mem δ α t.1 _) (clampOpenBall_mem u)
      (by linarith) hδ0.le (by ring)
  stepChoose_measurable := fun t => by
    have h1 : Measurable (fun p : (∀ _ : Fin t.1, EuclideanSpace ℝ (Fin d) × ℝ × Unit) ×
        EuclideanSpace ℝ (Fin d) => (1 - δ) • ogdStepCenter δ α t.1 (fun i => p.1 i)) :=
      ((measurable_ogdStepCenter δ α t.1).comp measurable_fst).const_smul (1 - δ)
    have h2 : Measurable (fun p : (∀ _ : Fin t.1, EuclideanSpace ℝ (Fin d) × ℝ × Unit) ×
        EuclideanSpace ℝ (Fin d) => δ • clampOpenBall p.2) :=
      (measurable_clampOpenBall.comp measurable_snd).const_smul δ
    exact h1.add h2

/-- Expected pseudo-regret bound for `ogdStepPolicy` under ANY admissible `ScalarOracleRun`
(used in Section 5 / Lemma 11 for the large-gap regime `G > d^{-1/6}`). -/
lemma expectedPseudoRegret_ogdStepPolicy_le (hd : 1 ≤ d) (_hT : 1 ≤ T)
    {δ α : ℝ} (hδ0 : 0 < δ) (hδ1 : δ < 1) (hα : 0 < α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun (ogdStepPolicy d T hd hδ0 hδ1 α) f) :
    expectedPseudoRegret run ≤
      1 / (2 * α) + α * (T : ℝ) * (2 * (d : ℝ) * ((d : ℝ) + 4)) / (2 * δ ^ 2) + (T : ℝ) * δ := by
  let _ := run.measΩ
  let _ := run.isProb
  have hprob_bk : IsProbabilityMeasure (ballKernelMeasure d) := isProbabilityMeasure_ballKernelMeasure hd
  let π := ogdStepPolicy d T hd hδ0 hδ1 α
  set V : ℝ := 2 * (d : ℝ) * ((d : ℝ) + 4)
  let X : ∀ n : ℕ, n ≤ T → run.Ω → EuclideanSpace ℝ (Fin d) := fun n hn ω =>
    ogdStepCenter δ α n fun i =>
      let ti : Fin T := ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩
      (run.preCoin ti ω, run.obs ti ω, run.postCoin ti ω)
  let Y : Fin T → run.Ω → EuclideanSpace ℝ (Fin d) := fun t ω =>
    stepAction π (fun s => run.preCoin s ω) (fun s => run.postCoin s ω) (fun s => run.obs s ω) t
  let G : Fin T → run.Ω → EuclideanSpace ℝ (Fin d) := fun t ω =>
    (((1 - δ) / δ) * run.obs t ω) • ballScore (run.preCoin t ω)
  have hY_eq : ∀ t ω, Y t ω = (1 - δ) • X t.1 t.isLt.le ω + δ • clampOpenBall (run.preCoin t ω) :=
    fun _ _ => rfl
  have hX_mem : ∀ n hn ω, X n hn ω ∈ UnitBall d := fun n _ ω => ogdStepCenter_mem δ α n _
  have hY_mem : ∀ t ω, Y t ω ∈ UnitBall d := fun t ω =>
    convex_unitBall (hX_mem t.1 t.isLt.le ω) (clampOpenBall_mem _) (by linarith) hδ0.le (by ring)
  let U : Fin T → run.Ω → EuclideanSpace ℝ (Fin d) := fun t ω => run.preCoin t ω
  let Vc : Fin T → run.Ω → Unit := fun t ω => run.postCoin t ω
  have hPre_filt : ∀ t : Fin T, @Measurable run.Ω (EuclideanSpace ℝ (Fin d)) (run.filt t) inferInstance
      (U t) := fun t => run.preCoin_meas t
  have hPost_next : ∀ (t : Fin T) (ht : t.1 + 1 < T),
      @Measurable run.Ω Unit (run.filt ⟨t.1 + 1, ht⟩) inferInstance
        (Vc t) := fun t ht => run.postCoin_meas_next t ht
  have hPost_meas : ∀ t : Fin T, Measurable (Vc t) := fun t => run.postCoin_meas t
  -- Measurability of `X` with respect to the pre-query filtration.
  have hX_meas_prev : ∀ (t : Fin T) (ht : 0 < t.1),
      let prev : Fin T := ⟨t.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) t.2⟩
      @Measurable run.Ω (EuclideanSpace ℝ (Fin d))
        (run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
          MeasurableSpace.comap (Vc prev) inferInstance) _ (X t.1 t.isLt.le) := by
    intro t ht
    let prev : Fin T := ⟨t.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) t.2⟩
    let mPrev := run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
      MeasurableSpace.comap (Vc prev) inferInstance
    refine (measurable_ogdStepCenter δ α t.1).comp (@measurable_pi_iff _ _ _ mPrev _ _ |>.mpr fun i => ?_)
    let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
    change @Measurable run.Ω (EuclideanSpace ℝ (Fin d) × ℝ × Unit) mPrev inferInstance
      (fun ω => (U ti ω, run.obs ti ω, Vc ti ω))
    by_cases hlast : i.1 = t.1 - 1
    · have hti : ti = prev := Fin.ext hlast
      rw [hti]
      have h1 : @Measurable run.Ω (EuclideanSpace ℝ (Fin d)) mPrev inferInstance (U prev) :=
        (hPre_filt prev).mono (le_trans le_sup_left le_sup_left) le_rfl
      have h2 : @Measurable run.Ω ℝ mPrev inferInstance (run.obs prev) :=
        (@comap_measurable _ _ inferInstance (run.obs prev)).mono (le_trans le_sup_right le_sup_left) le_rfl
      have h3 : @Measurable run.Ω Unit mPrev inferInstance (Vc prev) :=
        (@comap_measurable _ _ inferInstance (Vc prev)).mono le_sup_right le_rfl
      exact h1.prodMk (h2.prodMk h3)
    · have hsucc_le : i.1 + 1 ≤ t.1 - 1 := by omega
      have hsucc_lt : i.1 + 1 < T := by omega
      have hle_prev : run.filt ⟨i.1 + 1, hsucc_lt⟩ ≤ mPrev :=
        le_trans (run.filt_mono (Fin.mk_le_mk.mpr hsucc_le)) (le_trans le_sup_left le_sup_left)
      have hti_le : ti ≤ ⟨i.1 + 1, hsucc_lt⟩ := Fin.mk_le_mk.mpr (by omega)
      have h1 : @Measurable run.Ω (EuclideanSpace ℝ (Fin d)) mPrev inferInstance (U ti) :=
        (hPre_filt ti).mono (le_trans (run.filt_mono hti_le) hle_prev) le_rfl
      have h2 : @Measurable run.Ω ℝ mPrev inferInstance (run.obs ti) :=
        (run.obs_meas_next ti hsucc_lt).mono hle_prev le_rfl
      have h3 : @Measurable run.Ω Unit mPrev inferInstance (Vc ti) :=
        (hPost_next ti hsucc_lt).mono hle_prev le_rfl
      exact h1.prodMk (h2.prodMk h3)
  have hX_meas_filt : ∀ t : Fin T, @Measurable run.Ω (EuclideanSpace ℝ (Fin d)) (run.filt t) _
      (X t.1 t.isLt.le) := by
    intro t
    refine (measurable_ogdStepCenter δ α t.1).comp (@measurable_pi_iff _ _ _ (run.filt t) _ _ |>.mpr fun i => ?_)
    let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
    change @Measurable run.Ω (EuclideanSpace ℝ (Fin d) × ℝ × Unit) (run.filt t) inferInstance
      (fun ω => (U ti ω, run.obs ti ω, Vc ti ω))
    have hsucc_lt : i.1 + 1 < T := by omega
    have hle_t : run.filt ⟨i.1 + 1, hsucc_lt⟩ ≤ run.filt t :=
      run.filt_mono (Fin.mk_le_mk.mpr (by omega))
    have hti_le_t : ti ≤ t := Fin.mk_le_mk.mpr (by omega)
    have h1 : @Measurable run.Ω (EuclideanSpace ℝ (Fin d)) (run.filt t) inferInstance (U ti) :=
      (hPre_filt ti).mono (run.filt_mono hti_le_t) le_rfl
    have h2 : @Measurable run.Ω ℝ (run.filt t) inferInstance (run.obs ti) :=
      (run.obs_meas_next ti hsucc_lt).mono hle_t le_rfl
    have h3 : @Measurable run.Ω Unit (run.filt t) inferInstance (Vc ti) :=
      (hPost_next ti hsucc_lt).mono hle_t le_rfl
    exact h1.prodMk (h2.prodMk h3)
  have hX_meas : ∀ n hn, Measurable (X n hn) := by
    intro n hn
    refine (measurable_ogdStepCenter δ α n).comp (measurable_pi_iff.mpr fun i => ?_)
    let ti : Fin T := ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩
    exact ((hPre_filt ti).mono (run.filt_le ti) le_rfl).prodMk
      ((run.obs_meas ti).prodMk (hPost_meas ti))
  have hU_meas : ∀ t, Measurable (U t) :=
    fun t => (hPre_filt t).mono (run.filt_le t) le_rfl
  have hU_law : ∀ t, run.P.map (U t) = ballKernelMeasure d := fun t => run.preCoin_law t
  have hY_meas : ∀ t, Measurable (Y t) := fun t =>
    ((hX_meas t.1 t.isLt.le).const_smul (1 - δ)).add ((measurable_clampOpenBall.comp (hU_meas t)).const_smul δ)
  have hXU_indep : ∀ t : Fin T, IndepFun (X t.1 t.isLt.le) (U t) run.P := by
    intro t
    by_cases ht : 0 < t.1
    · have hind := run.preCoin_indep t ht
      rw [IndepFun_iff_Indep]
      exact (indep_of_indep_of_le_right hind (Measurable.comap_le (hX_meas_prev t ht))).symm
    · have ht0 : t.1 = 0 := Nat.eq_zero_of_not_pos ht
      have hconst : X t.1 t.isLt.le = fun _ => 0 := by ext ω; simp [X, ht0, ogdStepCenter]
      rw [hconst, indepFun_iff_measure_inter_preimage_eq_mul]
      intro s t' _ _
      by_cases h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ s
      · have hpre : (fun _ : run.Ω => (0 : EuclideanSpace ℝ (Fin d))) ⁻¹' s = Set.univ := by
          ext ω; simp [h0]
        rw [hpre, Set.univ_inter, measure_univ, one_mul]
      · have hpre : (fun _ : run.Ω => (0 : EuclideanSpace ℝ (Fin d))) ⁻¹' s = ∅ := by
          ext ω; simp [h0]
        rw [hpre, Set.empty_inter, measure_empty, zero_mul]
  have hint_sq_score := integrable_ballScore_norm_sq hd
  have hU_sq_int : ∀ t : Fin T, Integrable (fun ω => ‖ballScore (U t ω)‖ ^ 2) run.P := by
    intro t
    have hmp : MeasurePreserving (U t) run.P (ballKernelMeasure d) := ⟨hU_meas t, hU_law t⟩
    exact hmp.integrable_comp_of_integrable hint_sq_score
  -- Bound `∫ ω, ∑ t, f(Y_t ω) - T * f x` for every fixed `x ∈ UnitBall d`.
  have hfixed : ∀ x ∈ UnitBall d,
      (∫ ω, (∑ t : Fin T, f (Y t ω)) ∂run.P) - (T : ℝ) * f x ≤
        1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) + (T : ℝ) * δ := by
    intro x hx
    have hstep_path : ∀ (t : Fin T) (ω : run.Ω),
        2 * α * inner ℝ (G t ω) (X t.1 t.isLt.le ω - x) ≤
          ‖X t.1 t.isLt.le ω - x‖ ^ 2 - ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2 + α ^ 2 * ‖G t ω‖ ^ 2 := by
      intro t ω
      have hnext : X (t.1 + 1) t.isLt ω = projBall (X t.1 t.isLt.le ω - α • G t ω) := rfl
      have hproj := norm_projBall_sub_sq_le hx (X t.1 t.isLt.le ω - α • G t ω)
      rw [← hnext] at hproj
      have hexp : ‖X t.1 t.isLt.le ω - α • G t ω - x‖ ^ 2 =
          ‖X t.1 t.isLt.le ω - x‖ ^ 2 - 2 * α * inner ℝ (G t ω) (X t.1 t.isLt.le ω - x) +
            α ^ 2 * ‖G t ω‖ ^ 2 := by
        have hre : X t.1 t.isLt.le ω - α • G t ω - x = (X t.1 t.isLt.le ω - x) - α • G t ω := by abel
        rw [hre, norm_sub_sq_real, norm_smul, Real.norm_of_nonneg hα.le, mul_pow,
          real_inner_smul_right, real_inner_comm]
        ring
      linarith
    have hint_G_sq : ∀ t : Fin T, Integrable (fun ω => ‖G t ω‖ ^ 2) run.P := by
      intro t
      have hmeas : Measurable (fun ω => ‖G t ω‖ ^ 2) :=
        (((measurable_const.mul (run.obs_meas t)).smul (measurable_ballScore.comp (hU_meas t))).norm.pow_const 2)
      refine Integrable.mono' ((hU_sq_int t).const_mul (((1 - δ) / δ) ^ 2)) hmeas.aestronglyMeasurable ?_
      filter_upwards with ω
      have hz := run.obs_range t ω
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      dsimp [G]
      rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hz.1), mul_pow]
      have h1 : (((1 - δ) / δ) * run.obs t ω) ^ 2 ≤ ((1 - δ) / δ) ^ 2 := by
        rw [mul_pow]
        exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [hz.1, hz.2])
      exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    have hint_inner : ∀ t : Fin T, Integrable (fun ω => inner ℝ (G t ω) (X t.1 t.isLt.le ω - x)) run.P := by
      intro t
      have hmeas : Measurable (fun ω => inner ℝ (G t ω) (X t.1 t.isLt.le ω - x)) :=
        continuous_inner.measurable.comp
          (((measurable_const.mul (run.obs_meas t)).smul (measurable_ballScore.comp (hU_meas t))).prodMk
            ((hX_meas t.1 t.isLt.le).sub measurable_const))
      refine Integrable.mono' (((integrable_const (1 : ℝ)).add (hint_G_sq t)).const_mul 2)
        hmeas.aestronglyMeasurable ?_
      filter_upwards with ω
      have hXle : ‖X t.1 t.isLt.le ω - x‖ ≤ 2 := by
        calc ‖X t.1 t.isLt.le ω - x‖ ≤ ‖X t.1 t.isLt.le ω‖ + ‖x‖ := norm_sub_le _ _
          _ ≤ 1 + 1 := add_le_add (mem_unitBall_iff.mp (hX_mem t.1 t.isLt.le ω)) (mem_unitBall_iff.mp hx)
          _ = 2 := by norm_num
      rw [Real.norm_eq_abs]
      calc |inner ℝ (G t ω) (X t.1 t.isLt.le ω - x)|
          ≤ ‖G t ω‖ * ‖X t.1 t.isLt.le ω - x‖ := abs_real_inner_le_norm _ _
        _ ≤ ‖G t ω‖ * 2 := mul_le_mul_of_nonneg_left hXle (norm_nonneg _)
        _ ≤ 2 * (1 + ‖G t ω‖ ^ 2) := by nlinarith [sq_nonneg (‖G t ω‖ - 1)]
    have hint_dist : ∀ n hn, Integrable (fun ω => ‖X n hn ω - x‖ ^ 2) run.P := by
      intro n hn
      refine Integrable.of_bound
        (((hX_meas n hn).sub measurable_const).norm.pow_const 2).aestronglyMeasurable 4 ?_
      filter_upwards with ω
      have hXle : ‖X n hn ω - x‖ ≤ 2 := by
        calc ‖X n hn ω - x‖ ≤ ‖X n hn ω‖ + ‖x‖ := norm_sub_le _ _
          _ ≤ 1 + 1 := add_le_add (mem_unitBall_iff.mp (hX_mem n hn ω)) (mem_unitBall_iff.mp hx)
          _ = 2 := by norm_num
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [norm_nonneg (X n hn ω - x)]
    have hE_G_sq : ∀ t : Fin T, ∫ ω, ‖G t ω‖ ^ 2 ∂run.P ≤ V / δ ^ 2 := by
      intro t
      have hle_pt : ∀ ω, ‖G t ω‖ ^ 2 ≤ ((1 - δ) / δ) ^ 2 * ‖ballScore (run.preCoin t ω)‖ ^ 2 := by
        intro ω
        have hz := run.obs_range t ω
        dsimp [G]
        rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hz.1), mul_pow]
        have h1 : (((1 - δ) / δ) * run.obs t ω) ^ 2 ≤ ((1 - δ) / δ) ^ 2 := by
          rw [mul_pow]
          exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [hz.1, hz.2])
        exact mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
      have hE_sc : ∫ ω, ‖ballScore (U t ω)‖ ^ 2 ∂run.P = V := by
        have heq := MeasureTheory.integral_map (μ := run.P) (hU_meas t).aemeasurable
          (measurable_ballScore.norm.pow_const 2).aestronglyMeasurable
        rw [hU_law t] at heq
        rw [← heq]
        exact integral_norm_sq_ballScore hd
      calc ∫ ω, ‖G t ω‖ ^ 2 ∂run.P
          ≤ ∫ ω, ((1 - δ) / δ) ^ 2 * ‖ballScore (run.preCoin t ω)‖ ^ 2 ∂run.P :=
            integral_mono (hint_G_sq t) ((hU_sq_int t).const_mul _) hle_pt
        _ = ((1 - δ) / δ) ^ 2 * V := by rw [integral_const_mul, hE_sc]
        _ ≤ (1 / δ) ^ 2 * V := by
            have h1 : ((1 - δ) / δ) ^ 2 ≤ (1 / δ) ^ 2 := by
              have hle : (1 - δ) / δ ≤ 1 / δ := div_le_div_of_nonneg_right (by linarith) hδ0.le
              nlinarith [div_nonneg (by linarith : 0 ≤ 1 - δ) hδ0.le]
            exact mul_le_mul_of_nonneg_right h1 (by positivity)
        _ = V / δ ^ 2 := by ring
    -- Key step: use tower property (`obs_condExp`) + independence of `(X_t, U_t)` to prove `hE_supp`.
    have hE_supp : ∀ t : Fin T,
        ∫ ω, f (Y t ω) ∂run.P - (f x + δ) ≤
          ∫ ω, inner ℝ (G t ω) (X t.1 t.isLt.le ω - x) ∂run.P := by
      intro t
      -- 1) Replace `run.obs t ω` by `f (Y t ω)` using `condExp_mul_of_stronglyMeasurable_left`.
      let H : run.Ω → ℝ := fun ω =>
        ((1 - δ) / δ) * inner ℝ (ballScore (run.preCoin t ω)) (X t.1 t.isLt.le ω - x)
      have hH_meas_filt : @Measurable run.Ω ℝ (run.filt t) _ H :=
        measurable_const.mul (continuous_inner.measurable.comp
          ((@Measurable.comp _ _ _ (run.filt t) _ _ _ _ measurable_ballScore (run.preCoin_meas t)).prodMk
            ((hX_meas_filt t).sub measurable_const)))
      have hHZ_eq : (fun ω => inner ℝ (G t ω) (X t.1 t.isLt.le ω - x)) = H * run.obs t := by
        ext ω; dsimp [G, H]; rw [real_inner_smul_left]; ring
      have hobs_int : Integrable (run.obs t) run.P :=
        Integrable.of_bound (run.obs_meas t).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (run.obs_range t ω).1]; exact (run.obs_range t ω).2)
      have htower : ∫ ω, inner ℝ (G t ω) (X t.1 t.isLt.le ω - x) ∂run.P =
          ∫ ω, H ω * f (Y t ω) ∂run.P := by
        have hpull := condExp_mul_of_stronglyMeasurable_left (m := run.filt t) (μ := run.P)
          hH_meas_filt.stronglyMeasurable (by rw [← hHZ_eq]; exact hint_inner t) hobs_int
        have hce := run.obs_condExp t
        have hae : run.P[H * run.obs t | run.filt t] =ᵐ[run.P] fun ω => H ω * f (Y t ω) := by
          filter_upwards [hpull, hce] with ω h1 h2
          simpa [Pi.mul_apply, Y] using h1.trans (congrArg (H ω * ·) h2)
        have hint_ce := integral_condExp (m := run.filt t) (μ := run.P) (run.filt_le t) (f := H * run.obs t)
        rw [hHZ_eq, ← hint_ce, integral_congr_ae hae]
      rw [htower]
      -- 2) Express both `∫ f(Y_t)` and `∫ H * f(Y_t)` on the product measure `(P.map X_t).prod (ballKernelMeasure d)`.
      let νX : Measure (EuclideanSpace ℝ (Fin d)) := run.P.map (X t.1 t.isLt.le)
      have hprob_νX : IsProbabilityMeasure νX :=
        ⟨by rw [Measure.map_apply (hX_meas t.1 t.isLt.le) MeasurableSet.univ]; simp⟩
      have hmap_prod : run.P.map (fun ω => (X t.1 t.isLt.le ω, U t ω)) =
          νX.prod (ballKernelMeasure d) := by
        have h := (indepFun_iff_map_prod_eq_prod_map_map (hX_meas t.1 t.isLt.le).aemeasurable
          (hU_meas t).aemeasurable).mp (hXU_indep t)
        rw [h, hU_law t]
      have hmp_pair : MeasurePreserving (fun ω => (X t.1 t.isLt.le ω, U t ω))
          run.P (νX.prod (ballKernelMeasure d)) :=
        ⟨(hX_meas t.1 t.isLt.le).prodMk (hU_meas t), hmap_prod⟩
      let φ₁ : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) → ℝ :=
        fun p => f ((1 - δ) • p.1 + δ • clampOpenBall p.2)
      let φ₂ : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) → ℝ :=
        fun p => ((1 - δ) / δ) * inner ℝ (ballScore p.2) (p.1 - x) * f ((1 - δ) • p.1 + δ • clampOpenBall p.2)
      have hφ₁_meas : Measurable φ₁ :=
        hf.1.comp ((measurable_fst.const_smul (1 - δ)).add
          ((measurable_clampOpenBall.comp measurable_snd).const_smul δ))
      have hφ₂_meas : Measurable φ₂ :=
        ((measurable_const.mul (continuous_inner.measurable.comp
          ((measurable_ballScore.comp measurable_snd).prodMk
            (measurable_fst.sub measurable_const)))).mul hφ₁_meas)
      have hνX_ball : ∀ᵐ z ∂νX, z ∈ UnitBall d :=
        (ae_map_iff (hX_meas t.1 t.isLt.le).aemeasurable
          Metric.isClosed_closedBall.measurableSet).mpr
          (Filter.Eventually.of_forall fun ω => hX_mem t.1 t.isLt.le ω)
      have hφ₁_int : Integrable φ₁ (νX.prod (ballKernelMeasure d)) := by
        refine Integrable.of_bound hφ₁_meas.aestronglyMeasurable 1 ?_
        filter_upwards [Measure.quasiMeasurePreserving_fst.ae hνX_ball] with p hp
        have hmem : (1 - δ) • p.1 + δ • clampOpenBall p.2 ∈ UnitBall d :=
          convex_unitBall hp (clampOpenBall_mem p.2) (by linarith) hδ0.le (by ring)
        have hbd := hf.2.2 _ hmem
        rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2
      have hφ₂_int : Integrable φ₂ (νX.prod (ballKernelMeasure d)) := by
        refine Integrable.mono'
          ((((integrable_const (1 : ℝ)).add (hint_sq_score.comp_snd νX)).const_mul (2 * ((1 - δ) / δ))))
          hφ₂_meas.aestronglyMeasurable ?_
        filter_upwards [Measure.quasiMeasurePreserving_fst.ae hνX_ball] with p hp
        have hmem : (1 - δ) • p.1 + δ • clampOpenBall p.2 ∈ UnitBall d :=
          convex_unitBall hp (clampOpenBall_mem p.2) (by linarith) hδ0.le (by ring)
        have hbd := hf.2.2 _ hmem
        have hple : ‖p.1 - x‖ ≤ 2 := by
          calc ‖p.1 - x‖ ≤ ‖p.1‖ + ‖x‖ := norm_sub_le _ _
            _ ≤ 1 + 1 := add_le_add (mem_unitBall_iff.mp hp) (mem_unitBall_iff.mp hx)
            _ = 2 := by norm_num
        rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg (div_nonneg (by linarith) hδ0.le),
          abs_of_nonneg hbd.1]
        have hsc : |inner ℝ (ballScore p.2) (p.1 - x)| ≤ 2 * (1 + ‖ballScore p.2‖ ^ 2) := by
          calc |inner ℝ (ballScore p.2) (p.1 - x)|
              ≤ ‖ballScore p.2‖ * ‖p.1 - x‖ := abs_real_inner_le_norm _ _
            _ ≤ ‖ballScore p.2‖ * 2 := mul_le_mul_of_nonneg_left hple (norm_nonneg _)
            _ ≤ 2 * (1 + ‖ballScore p.2‖ ^ 2) := by nlinarith [sq_nonneg (‖ballScore p.2‖ - 1)]
        have h1 : ((1 - δ) / δ) * |inner ℝ (ballScore p.2) (p.1 - x)| * f ((1 - δ) • p.1 + δ • clampOpenBall p.2) ≤
            ((1 - δ) / δ) * |inner ℝ (ballScore p.2) (p.1 - x)| :=
          mul_le_of_le_one_right (mul_nonneg (div_nonneg (by linarith) hδ0.le) (abs_nonneg _)) hbd.2
        have h2 := mul_le_mul_of_nonneg_left hsc (div_nonneg (by linarith : 0 ≤ 1 - δ) hδ0.le)
        change ((1 - δ) / δ) * |inner ℝ (ballScore p.2) (p.1 - x)| * f ((1 - δ) • p.1 + δ • clampOpenBall p.2) ≤ 2 * ((1 - δ) / δ) * (1 + ‖ballScore p.2‖ ^ 2)
        linarith
      have heq1 : ∫ ω, f (Y t ω) ∂run.P = ∫ z, (∫ u, φ₁ (z, u) ∂(ballKernelMeasure d)) ∂νX := by
        rw [← MeasureTheory.integral_prod _ hφ₁_int, ← hmap_prod,
          MeasureTheory.integral_map ((hX_meas t.1 t.isLt.le).prodMk (hU_meas t)).aemeasurable
            hφ₁_meas.aestronglyMeasurable]
        rfl
      have heq2 : ∫ ω, H ω * f (Y t ω) ∂run.P = ∫ z, (∫ u, φ₂ (z, u) ∂(ballKernelMeasure d)) ∂νX := by
        rw [← MeasureTheory.integral_prod _ hφ₂_int, ← hmap_prod,
          MeasureTheory.integral_map ((hX_meas t.1 t.isLt.le).prodMk (hU_meas t)).aemeasurable
            hφ₂_meas.aestronglyMeasurable]
        rfl
      rw [heq1, heq2]
      have hconst : f x + δ = ∫ _z, (f x + δ) ∂νX := by simp
      rw [hconst, ← integral_sub hφ₁_int.integral_prod_left (integrable_const _)]
      refine integral_mono_ae ((hφ₁_int.integral_prod_left).sub (integrable_const _))
        hφ₂_int.integral_prod_left ?_
      filter_upwards [hνX_ball] with z hz
      have hI1 : ∫ u, φ₁ (z, u) ∂(ballKernelMeasure d) = ballSmooth f δ z := by
        refine integral_congr_ae ?_
        filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
        simp [φ₁, clampOpenBall, hu]
      have hI2 : ∫ u, φ₂ (z, u) ∂(ballKernelMeasure d) = inner ℝ (ballSmoothGrad f δ z) (z - x) := by
        have hae2 : (fun u => φ₂ (z, u)) =ᵐ[ballKernelMeasure d]
            fun u => inner ℝ ((((1 - δ) / δ) * f ((1 - δ) • z + δ • u)) • ballScore u) (z - x) := by
          filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
          simp only [φ₂, clampOpenBall, hu, ↓reduceIte, real_inner_smul_left]
          ring
        rw [integral_congr_ae hae2]
        have hint_u : Integrable (fun u : EuclideanSpace ℝ (Fin d) =>
            (((1 - δ) / δ) * f ((1 - δ) • z + δ • u)) • ballScore u) (ballKernelMeasure d) := by
          have hmeas_u : Measurable (fun u : EuclideanSpace ℝ (Fin d) =>
              (((1 - δ) / δ) * f ((1 - δ) • z + δ • u)) • ballScore u) :=
            (measurable_const.mul (hf.1.comp (continuous_const.add (continuous_id.const_smul δ)).measurable)).smul measurable_ballScore
          refine Integrable.mono' (((integrable_const (1 : ℝ)).add hint_sq_score).const_mul ((1 - δ) / δ))
            hmeas_u.aestronglyMeasurable ?_
          filter_upwards [ballKernelMeasure_ae_ball hd] with u hu
          have hmem : (1 - δ) • z + δ • u ∈ UnitBall d :=
            convex_unitBall hz (mem_unitBall_iff.mpr hu.le) (by linarith) hδ0.le (by ring)
          have hfbd := hf.2.2 _ hmem
          rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (div_nonneg (by linarith) hδ0.le) hfbd.1)]
          have h1 : ‖ballScore u‖ ≤ 1 + ‖ballScore u‖ ^ 2 := by nlinarith [sq_nonneg (‖ballScore u‖ - 1)]
          have h2 : ((1 - δ) / δ) * f ((1 - δ) • z + δ • u) ≤ (1 - δ) / δ :=
            mul_le_of_le_one_right (div_nonneg (by linarith) hδ0.le) hfbd.2
          exact mul_le_mul h2 h1 (norm_nonneg _) (div_nonneg (by linarith) hδ0.le)
        exact ((innerSL ℝ).flip (z - x)).integral_comp_comm hint_u
      rw [hI1, hI2]
      have h1 := ballSmooth_le_add_delta hd hf hδ0 hδ1 hx
      have h2 := ballSmooth_supporting_ineq hd hf hδ0 hδ1 hz hx
      linarith
    -- Integrate `hstep_path` and telescope over `t : Fin T`.
    have hstep_E : ∀ t : Fin T,
        2 * α * (∫ ω, f (Y t ω) ∂run.P - (f x + δ)) ≤
          (∫ ω, ‖X t.1 t.isLt.le ω - x‖ ^ 2 ∂run.P - ∫ ω, ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2 ∂run.P) +
            α ^ 2 * (V / δ ^ 2) := by
      intro t
      have h1 : 2 * α * ∫ ω, inner ℝ (G t ω) (X t.1 t.isLt.le ω - x) ∂run.P ≤
          (∫ ω, ‖X t.1 t.isLt.le ω - x‖ ^ 2 ∂run.P - ∫ ω, ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2 ∂run.P) +
            α ^ 2 * ∫ ω, ‖G t ω‖ ^ 2 ∂run.P := by
        have hsub : Integrable (fun ω => ‖X t.1 t.isLt.le ω - x‖ ^ 2 - ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2) run.P :=
          (hint_dist t.1 t.isLt.le).sub (hint_dist (t.1 + 1) t.isLt)
        rw [← integral_const_mul, ← integral_sub (hint_dist t.1 t.isLt.le) (hint_dist (t.1 + 1) t.isLt),
          ← integral_const_mul, ← integral_add hsub ((hint_G_sq t).const_mul _)]
        exact integral_mono ((hint_inner t).const_mul _)
          (hsub.add ((hint_G_sq t).const_mul _))
          (hstep_path t)
      have h2 := mul_le_mul_of_nonneg_left (hE_supp t) (by linarith : 0 ≤ 2 * α)
      have h3 := mul_le_mul_of_nonneg_left (hE_G_sq t) (sq_nonneg α)
      linarith
    have hint_fY : ∀ t : Fin T, Integrable (fun ω => f (Y t ω)) run.P := fun t =>
      Integrable.of_bound (hf.1.comp (hY_meas t)).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => by
        have hbd := hf.2.2 _ (hY_mem t ω)
        rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2)
    have hsum := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin T))) fun t _ => hstep_E t
    rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← integral_finsetSum Finset.univ (fun t _ => hint_fY t),
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    -- Telescope `∑ t : Fin T, (D t - D (t + 1)) ≤ 1`.
    let D : ℕ → ℝ := fun k => if hk : k ≤ T then ∫ ω, ‖X k hk ω - x‖ ^ 2 ∂run.P else 0
    have htele : ∑ t : Fin T, (∫ ω, ‖X t.1 t.isLt.le ω - x‖ ^ 2 ∂run.P -
        ∫ ω, ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2 ∂run.P) ≤ 1 := by
      have hrewrite : ∑ t : Fin T, (∫ ω, ‖X t.1 t.isLt.le ω - x‖ ^ 2 ∂run.P -
            ∫ ω, ‖X (t.1 + 1) t.isLt ω - x‖ ^ 2 ∂run.P) =
          ∑ k ∈ Finset.range T, (D k - D (k + 1)) := by
        rw [← Fin.sum_univ_eq_sum_range]
        refine Finset.sum_congr rfl fun t _ => by
          dsimp [D]; simp [t.isLt.le, t.isLt]
      rw [hrewrite, Finset.sum_range_sub']
      have hD0 : D 0 ≤ 1 := by
        dsimp [D]
        have hpt : ∀ ω, ‖X 0 (Nat.zero_le T) ω - x‖ ^ 2 = ‖x‖ ^ 2 := fun ω => by simp [X, ogdStepCenter]
        simp_rw [hpt, integral_const, probReal_univ, one_smul]
        have hx1 : ‖x‖ ≤ 1 := mem_unitBall_iff.mp hx
        nlinarith [norm_nonneg x]
      have hDT : 0 ≤ D T := by
        dsimp [D]; simp only [le_rfl, ↓reduceDIte]
        exact integral_nonneg fun _ => sq_nonneg _
      linarith
    have h2α_pos : 0 < 2 * α := by linarith
    have hdiv := (le_div_iff₀' h2α_pos).mpr (by linarith :
      2 * α * ((∫ ω, ∑ t : Fin T, f (Y t ω) ∂run.P) - (T : ℝ) * (f x + δ)) ≤
        1 + (T : ℝ) * (α ^ 2 * (V / δ ^ 2)))
    have hrhs_eq : (1 + (T : ℝ) * (α ^ 2 * (V / δ ^ 2))) / (2 * α) =
        1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) := by
      field_simp [hα.ne', hδ0.ne']
    linarith
  -- Pass to `⨅ x : UnitBall d, f x.1`.
  have hinf_le : (∫ ω, (∑ t : Fin T, f (Y t ω)) ∂run.P) -
        (1 / (2 * α) + α * (T : ℝ) * V / (2 * δ ^ 2) + (T : ℝ) * δ) ≤
      (T : ℝ) * ⨅ x : UnitBall d, f x.1 := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    have hT_nn : (0 : ℝ) ≤ (T : ℝ) := Nat.cast_nonneg T
    by_cases hT0 : T = 0
    · subst hT0; simp; positivity
    · have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero hT0
      rw [← div_le_iff₀' hT_pos]
      refine le_ciInf fun x => ?_
      rw [div_le_iff₀' hT_pos]
      linarith [hfixed x.1 x.2]
  have hint_fY : ∀ t : Fin T, Integrable (fun ω => f (Y t ω)) run.P := fun t =>
    Integrable.of_bound (hf.1.comp (hY_meas t)).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => by
      have hbd := hf.2.2 _ (hY_mem t ω)
      rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2)
  have hreg_split : expectedPseudoRegret run =
      (∫ ω, (∑ t : Fin T, f (Y t ω)) ∂run.P) - (T : ℝ) * ⨅ x : UnitBall d, f x.1 := by
    unfold expectedPseudoRegret
    have heq : (fun ω => ∑ t : Fin T, (f (Y t ω) - ⨅ x : UnitBall d, f x.1)) =
        fun ω => (∑ t : Fin T, f (Y t ω)) - (T : ℝ) * ⨅ x : UnitBall d, f x.1 := by
      ext ω
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    change ∫ ω, ∑ t : Fin T, (f (Y t ω) - ⨅ x : UnitBall d, f x.1) ∂run.P = _
    rw [heq, integral_sub (integrable_finsetSum Finset.univ fun t _ => hint_fY t) (integrable_const _)]
    simp
  rw [hreg_split]
  linarith

end ShortHorizonScalarOracle

end ML2BCO
