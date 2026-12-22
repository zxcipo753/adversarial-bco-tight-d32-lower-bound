module

public import Mathlib.Probability.Distributions.Gaussian.Real
public import Mathlib.Probability.Distributions.Gaussian.Multivariate
public import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
public import Mathlib.MeasureTheory.Group.Integral
public import Mathlib.Analysis.Calculus.ParametricIntegral
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import ML2BCOLean.ConvexBall

/-!
# Multivariate Standard Gaussian and Smoothing Identities

This module builds the reusable Gaussian analysis toolkit for Sections 5–9 of the paper:
* `stdGauss d`: standard Gaussian measure on `EuclideanSpace ℝ (Fin d)` (alias for Mathlib's
  `ProbabilityTheory.stdGaussian`), together with its explicit Lebesgue density
  `stdGaussDensity d x = (2π)^{-d/2} exp(-‖x‖²/2)`.
* Rotational invariance, 1D linear projection laws, orthogonal splitting (`a W₁ + b W₂ ~ W`),
  exact MGF `E[exp⟨a, W⟩] = exp(‖a‖²/2)`, quadratic exponential moment `E[exp(‖W‖²/4)] = 2^{d/2}`,
  all polynomial moments, and directional/radial tail inequalities.
* Gaussian smoothing `gaussSmooth`, `gaussGrad`, `gaussHessBilin` for arbitrary measurable
  functions of polynomial growth, including exact 1st and 2nd Fréchet differentiation under the
  integral sign, convexity / PSD Hessian for convex functions, Gaussian integration by parts for
  `C¹` functions, and nonsmooth Lipschitz Hessian bounds by vanishing-Gaussian mollification.
-/

@[expose] public section

open scoped BigOperators RealInnerProductSpace ENNReal NNReal
open MeasureTheory ProbabilityTheory Filter Topology Set

namespace ML2BCO

section StdGauss

/-- Standard Gaussian probability measure on `EuclideanSpace ℝ (Fin d)`. -/
noncomputable abbrev stdGauss (d : ℕ) : Measure (EuclideanSpace ℝ (Fin d)) :=
  ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin d))

/-- Standard `d`-dimensional Gaussian Lebesgue density `(2π)^{-d/2} exp(-‖x‖²/2)`. -/
noncomputable def stdGaussDensity (d : ℕ) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (-‖x‖ ^ 2 / 2)

lemma stdGaussDensity_pos (d : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    0 < stdGaussDensity d x := by
  unfold stdGaussDensity
  have hpi : 0 < 2 * Real.pi := by positivity
  exact mul_pos (Real.rpow_pos_of_pos hpi _) (Real.exp_pos _)

lemma stdGaussDensity_nonneg (d : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    0 ≤ stdGaussDensity d x := (stdGaussDensity_pos d x).le

lemma continuous_stdGaussDensity (d : ℕ) : Continuous (stdGaussDensity d) := by
  unfold stdGaussDensity
  exact continuous_const.mul (Real.continuous_exp.comp (((continuous_norm.pow 2).neg).div_const 2))

lemma stdGaussDensity_eq_prod (d : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    stdGaussDensity d x = ∏ i : Fin d, gaussianPDFReal 0 1 (x.ofLp i) := by
  unfold stdGaussDensity
  simp only [gaussianPDFReal_def, sub_zero, NNReal.coe_one, mul_one, Finset.prod_mul_distrib,
    Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← Real.exp_sum]
  congr 1
  · have hpi : 0 < 2 * Real.pi := by positivity
    rw [Real.sqrt_eq_rpow, ← Real.rpow_neg hpi.le, ← Real.rpow_natCast, ← Real.rpow_mul hpi.le]
    congr 1; ring
  · congr 1
    rw [EuclideanSpace.norm_sq_eq]
    simp only [Real.norm_eq_abs, sq_abs, ← Finset.sum_div, ← Finset.sum_neg_distrib]

lemma stdGauss_eq_map_toLp (d : ℕ) :
    stdGauss d = (Measure.pi fun _ : Fin d => gaussianReal 0 1).map (WithLp.toLp 2) := by
  have h := stdGaussian_eq_map_pi_orthonormalBasis (EuclideanSpace.basisFun (Fin d) ℝ)
  have hfun : (fun x : Fin d → ℝ => ∑ i : Fin d, x i • EuclideanSpace.basisFun (Fin d) ℝ i) =
      WithLp.toLp 2 := by
    ext x i
    simp [EuclideanSpace.basisFun_apply, Pi.single_apply]
  rw [hfun] at h
  exact h

/-- Helper: Tonelli factorization of `∫⁻ x, ∏ i : Fin n, g i (x i) ∂(Measure.pi μ)` on `Fin n`. -/
private lemma lintegral_fin_prod_pi : ∀ (n : ℕ) (μ : Fin n → Measure ℝ) [∀ i, SigmaFinite (μ i)]
    (g : Fin n → ℝ → ℝ≥0∞) (_hg : ∀ i, Measurable (g i)),
    ∫⁻ x : Fin n → ℝ, ∏ i : Fin n, g i (x i) ∂(Measure.pi μ) =
      ∏ i : Fin n, ∫⁻ t : ℝ, g i t ∂(μ i)
  | 0, μ, _, g, _ => by
      have hprob : Measure.pi μ Set.univ = 1 := by simp
      simp [hprob]
  | n + 1, μ, _, g, hg => by
      let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0
      have hmp := MeasureTheory.measurePreserving_piFinSuccAbove μ 0
      rw [← hmp.symm.lintegral_comp_emb e.symm.measurableEmbedding]
      have hfactor : ∀ p : ℝ × (Fin n → ℝ),
          (∏ i : Fin (n + 1), g i (e.symm p i)) =
            g 0 p.1 * ∏ j : Fin n, g j.succ (p.2 j) := fun p => by
        rw [Fin.prod_univ_succ]
        have h0 : e.symm p 0 = p.1 :=
          Fin.insertNth_apply_same (α := fun _ : Fin (n + 1) => ℝ) 0 p.1 p.2
        have hs : ∀ j : Fin n, e.symm p j.succ = p.2 j := fun j =>
          Fin.insertNth_apply_succAbove (α := fun _ : Fin (n + 1) => ℝ) 0 p.1 p.2 j
        rw [h0]
        exact congrArg (g 0 p.1 * ·) (Finset.prod_congr rfl fun j _ => by rw [hs j])
      have hcongr : (fun p : ℝ × (Fin n → ℝ) => (fun x => ∏ i : Fin (n + 1), g i (x i)) (e.symm p)) =
          fun p => g 0 p.1 * ∏ j : Fin n, g j.succ (p.2 j) := funext hfactor
      rw [show (∫⁻ p, (fun x => ∏ i : Fin (n + 1), g i (x i)) (e.symm p)
            ∂((μ 0).prod (Measure.pi fun j => μ (Fin.succAbove 0 j)))) =
          ∫⁻ p, g 0 p.1 * ∏ j : Fin n, g j.succ (p.2 j)
            ∂((μ 0).prod (Measure.pi fun j => μ (Fin.succAbove 0 j))) from
        congrArg (fun F => ∫⁻ p, F p ∂((μ 0).prod (Measure.pi fun j => μ (Fin.succAbove 0 j)))) hcongr]
      have hprod_meas : Measurable (fun y : Fin n → ℝ => ∏ j : Fin n, g j.succ (y j)) :=
        Finset.measurable_prod Finset.univ fun j _ => (hg j.succ).comp (measurable_pi_apply j)
      rw [lintegral_prod_mul (hg 0).aemeasurable hprod_meas.aemeasurable,
        lintegral_fin_prod_pi n (fun j => μ (Fin.succAbove 0 j)) (fun j => g j.succ) (fun j => hg j.succ),
        Fin.prod_univ_succ]
      simp only [Fin.succAbove_zero]

/-- Product of `withDensity` measures on `Fin d` equals the product measure with the product density. -/
private lemma pi_withDensity_eq_withDensity_prod_fin (d : ℕ)
    (μ : Fin d → Measure ℝ) [∀ i, SigmaFinite (μ i)]
    (f : Fin d → ℝ → ℝ≥0∞) (hf : ∀ i, Measurable (f i))
    (hfin : ∀ i, ∫⁻ x, f i x ∂(μ i) ≠ ⊤) :
    Measure.pi (fun i => (μ i).withDensity (f i)) =
      (Measure.pi μ).withDensity (fun x => ∏ i, f i (x i)) := by
  have hfin_i : ∀ i, IsFiniteMeasure ((μ i).withDensity (f i)) := fun i =>
    ⟨by rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]; exact (hfin i).lt_top⟩
  refine Measure.pi_eq fun s hs => ?_
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs)]
  have h_ind : ∀ x : Fin d → ℝ,
      (Set.univ.pi s).indicator (fun x => ∏ i, f i (x i)) x =
        ∏ i, (s i).indicator (f i) (x i) := by
    intro x
    by_cases hx : x ∈ Set.univ.pi s
    · rw [Set.indicator_of_mem hx]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [Set.indicator_of_mem (hx i (Set.mem_univ i))]
    · rw [Set.indicator_of_notMem hx]
      simp only [Set.mem_univ_pi, not_forall] at hx
      obtain ⟨j, hj⟩ := hx
      symm
      exact Finset.prod_eq_zero (Finset.mem_univ j) (Set.indicator_of_notMem hj _)
  rw [← lintegral_indicator (MeasurableSet.univ_pi hs)]
  simp_rw [h_ind]
  rw [lintegral_fin_prod_pi d μ (fun i x => (s i).indicator (f i) x)
    (fun i => (hf i).indicator (hs i))]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [withDensity_apply _ (hs i), lintegral_indicator (hs i)]

lemma stdGauss_eq_withDensity (d : ℕ) :
    stdGauss d = volume.withDensity (fun x => ENNReal.ofReal (stdGaussDensity d x)) := by
  rw [stdGauss_eq_map_toLp]
  have h1 : (Measure.pi fun _ : Fin d => gaussianReal 0 1) =
      (Measure.pi fun _ : Fin d => (volume : Measure ℝ)).withDensity
        (fun x => ∏ i : Fin d, gaussianPDF 0 1 (x i)) := by
    have hpi_eq : (fun _ : Fin d => gaussianReal 0 1) =
        fun _ : Fin d => (volume : Measure ℝ).withDensity (gaussianPDF 0 1) :=
      funext fun _ => gaussianReal_of_var_ne_zero 0 one_ne_zero
    rw [hpi_eq]
    refine pi_withDensity_eq_withDensity_prod_fin d (fun _ => volume) (fun _ => gaussianPDF 0 1)
      (fun _ => measurable_gaussianPDF 0 1) (fun _ => ?_)
    have h1 := lintegral_gaussianPDF_eq_one (μ := 0) (v := 1) one_ne_zero
    rw [h1]; exact ENNReal.one_ne_top
  rw [h1]
  let e : (Fin d → ℝ) ≃ᵐ EuclideanSpace ℝ (Fin d) :=
    (MeasurableEquiv.toLp 2 (Fin d → ℝ))
  have hmp : MeasurePreserving e (volume : Measure (Fin d → ℝ)) (volume : Measure (EuclideanSpace ℝ (Fin d))) :=
    PiLp.volume_preserving_toLp (Fin d)
  ext s hs
  change (Measure.map e ((Measure.pi fun _ : Fin d => (volume : Measure ℝ)).withDensity
    (fun x => ∏ i : Fin d, gaussianPDF 0 1 (x i)))) s =
    (volume.withDensity (fun x => ENNReal.ofReal (stdGaussDensity d x))) s
  rw [Measure.map_apply e.measurable hs, withDensity_apply _ (e.measurable hs),
    withDensity_apply _ hs]
  have hvol : (Measure.pi fun _ : Fin d => (volume : Measure ℝ)) = (volume : Measure (Fin d → ℝ)) := rfl
  rw [hvol]
  have hcomp : ∫⁻ x in s, ENNReal.ofReal (stdGaussDensity d x) ∂volume =
      ∫⁻ y in e ⁻¹' s, ENNReal.ofReal (stdGaussDensity d (e y)) ∂volume := by
    rw [← lintegral_indicator hs, ← lintegral_indicator (e.measurable hs),
      ← hmp.lintegral_comp_emb e.measurableEmbedding]
    refine lintegral_congr fun y => ?_
    by_cases hy : e y ∈ s
    · rw [Set.indicator_of_mem hy, Set.indicator_of_mem (show y ∈ e ⁻¹' s from hy)]
    · rw [Set.indicator_of_notMem hy, Set.indicator_of_notMem (show y ∉ e ⁻¹' s from hy)]
  rw [hcomp]
  refine setLIntegral_congr_fun (e.measurable hs) fun y _ => ?_
  rw [stdGaussDensity_eq_prod]
  have hprod : ENNReal.ofReal (∏ i : Fin d, gaussianPDFReal 0 1 ((e y).ofLp i)) =
      ∏ i : Fin d, ENNReal.ofReal (gaussianPDFReal 0 1 (y i)) := by
    rw [ENNReal.ofReal_prod_of_nonneg (fun i _ => gaussianPDFReal_nonneg 0 1 _)]
    rfl
  rw [hprod]
  rfl

lemma integral_stdGauss_eq_volume {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (d : ℕ) (g : EuclideanSpace ℝ (Fin d) → E) :
    ∫ x, g x ∂(stdGauss d) = ∫ x, stdGaussDensity d x • g x ∂volume := by
  rw [stdGauss_eq_withDensity, integral_withDensity_eq_integral_toReal_smul
    ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  congr 1; ext x
  rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d x)]

lemma stdGauss_map_linearIsometryEquiv {d : ℕ}
    (U : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)) :
    (stdGauss d).map U = stdGauss d :=
  stdGaussian_map U

lemma stdGauss_map_inner {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    (stdGauss d).map (fun w => inner ℝ u w) = gaussianReal 0 (Real.toNNReal (‖u‖ ^ 2)) := by
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ u w) :=
    (innerSL ℝ u).continuous.measurable
  have hprob1 : IsProbabilityMeasure ((stdGauss d).map (fun w => inner ℝ u w)) :=
    ⟨by rw [Measure.map_apply hmeas MeasurableSet.univ]; simp⟩
  refine Measure.ext_of_charFun (funext fun t : ℝ => ?_)
  rw [charFun_apply_real, charFun_gaussianReal]
  have hcont_exp : Continuous (fun y : ℝ => Complex.exp ((t : ℂ) * (y : ℂ) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((continuous_const.mul Complex.continuous_ofReal).mul continuous_const)
  rw [MeasureTheory.integral_map hmeas.aemeasurable hcont_exp.aestronglyMeasurable]
  have hcf := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (t • u)
  rw [charFun_apply] at hcf
  have heq : (∫ w, Complex.exp ((t : ℂ) * (inner ℝ u w : ℂ) * Complex.I) ∂(stdGauss d)) =
      ∫ w, Complex.exp (inner ℝ w (t • u) * Complex.I) ∂(stdGauss d) := by
    congr 1; ext w
    rw [real_inner_smul_right, real_inner_comm w u, Complex.ofReal_mul]
  rw [heq, hcf]
  congr 1
  simp only [norm_smul, Real.norm_eq_abs, mul_pow, Real.coe_toNNReal _ (sq_nonneg _),
    Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_zero]
  have ht : (↑|t| : ℂ) ^ 2 = (t : ℂ) ^ 2 := by rw [← Complex.ofReal_pow, sq_abs, Complex.ofReal_pow]
  rw [ht]
  ring

lemma stdGauss_map_inner_unit {d : ℕ} {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ = 1) :
    (stdGauss d).map (fun w => inner ℝ u w) = gaussianReal 0 1 := by
  rw [stdGauss_map_inner u]
  congr 1
  simp [hu]

lemma stdGauss_add_indep {d : ℕ} {a b : ℝ} (hab : a ^ 2 + b ^ 2 = 1) :
    ((stdGauss d).prod (stdGauss d)).map (fun p => a • p.1 + b • p.2) = stdGauss d := by
  have hmeas : Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => a • p.1 + b • p.2) :=
    (measurable_fst.const_smul a).add (measurable_snd.const_smul b)
  have hprob : IsProbabilityMeasure (((stdGauss d).prod (stdGauss d)).map (fun p => a • p.1 + b • p.2)) :=
    ⟨by rw [Measure.map_apply hmeas MeasurableSet.univ]; simp⟩
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_stdGaussian, charFun_apply]
  have hcont_exp : Continuous (fun x : EuclideanSpace ℝ (Fin d) => Complex.exp (↑(inner ℝ x t) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp ((innerSL ℝ).flip t).continuous).mul continuous_const)
  rw [MeasureTheory.integral_map hmeas.aemeasurable hcont_exp.aestronglyMeasurable]
  have hsplit : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      Complex.exp (↑(inner ℝ (a • p.1 + b • p.2) t) * Complex.I)) =
      fun p => Complex.exp (↑(inner ℝ p.1 (a • t)) * Complex.I) *
        Complex.exp (↑(inner ℝ p.2 (b • t)) * Complex.I) := by
    ext p
    rw [← Complex.exp_add, inner_add_left, real_inner_smul_left, real_inner_smul_left,
      real_inner_smul_right, real_inner_smul_right]
    push_cast; ring_nf
  rw [hsplit, MeasureTheory.integral_prod_mul
    (f := fun x : EuclideanSpace ℝ (Fin d) => Complex.exp (↑(inner ℝ x (a • t)) * Complex.I))
    (g := fun y : EuclideanSpace ℝ (Fin d) => Complex.exp (↑(inner ℝ y (b • t)) * Complex.I))]
  have h1 := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (a • t)
  have h2 := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (b • t)
  rw [charFun_apply] at h1 h2
  rw [h1, h2, ← Complex.exp_add]
  congr 1
  simp only [norm_smul, Real.norm_eq_abs, Complex.ofReal_mul, mul_pow]
  have ha : (↑|a| : ℂ) ^ 2 = (↑a : ℂ) ^ 2 := by rw [← Complex.ofReal_pow, sq_abs, Complex.ofReal_pow]
  have hb : (↑|b| : ℂ) ^ 2 = (↑b : ℂ) ^ 2 := by rw [← Complex.ofReal_pow, sq_abs, Complex.ofReal_pow]
  rw [ha, hb]
  have hsum : (↑a : ℂ) ^ 2 + (↑b : ℂ) ^ 2 = 1 := by exact_mod_cast hab
  calc -((a : ℂ) ^ 2 * (‖t‖ : ℂ) ^ 2) / 2 + -((b : ℂ) ^ 2 * (‖t‖ : ℂ) ^ 2) / 2
      = -(((a : ℂ) ^ 2 + (b : ℂ) ^ 2) * (‖t‖ : ℂ) ^ 2) / 2 := by ring
    _ = -(‖t‖ : ℂ) ^ 2 / 2 := by rw [hsum]; simp

lemma stdGauss_integrable_exp_inner {d : ℕ} (a : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => Real.exp (inner ℝ a w)) (stdGauss d) := by
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ a w) :=
    (innerSL ℝ a).continuous.measurable
  have hmp : MeasurePreserving (fun w => inner ℝ a w) (stdGauss d)
      (gaussianReal 0 (Real.toNNReal (‖a‖ ^ 2))) := ⟨hmeas, stdGauss_map_inner a⟩
  have hint1 : Integrable (fun x : ℝ => Real.exp (1 * x)) (gaussianReal 0 (Real.toNNReal (‖a‖ ^ 2))) :=
    integrable_exp_mul_gaussianReal 1
  exact (hmp.integrable_comp_of_integrable hint1).congr (Filter.Eventually.of_forall fun w => by simp)

lemma stdGauss_integral_exp_inner {d : ℕ} (a : EuclideanSpace ℝ (Fin d)) :
    ∫ w, Real.exp (inner ℝ a w) ∂(stdGauss d) = Real.exp (‖a‖ ^ 2 / 2) := by
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ a w) :=
    (innerSL ℝ a).continuous.measurable
  have heq := MeasureTheory.integral_map (μ := stdGauss d) hmeas.aemeasurable
    Real.continuous_exp.aestronglyMeasurable
  rw [stdGauss_map_inner a] at heq
  rw [← heq]
  have hmgf := congrFun (mgf_id_gaussianReal (μ := 0) (v := Real.toNNReal (‖a‖ ^ 2))) 1
  simp only [mgf, id_eq, one_mul, zero_add, one_pow, mul_one, Real.coe_toNNReal _ (sq_nonneg _)] at hmgf
  exact hmgf

lemma stdGauss_integrable_exp_quarter_norm_sq (d : ℕ) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (‖w‖ ^ 2 / 4)) (stdGauss d) := by
  rw [stdGauss_eq_withDensity, integrable_withDensity_iff
    ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  have heq : (fun w : EuclideanSpace ℝ (Fin d) =>
        Real.exp (‖w‖ ^ 2 / 4) * (ENNReal.ofReal (stdGaussDensity d w)).toReal) =
      fun w => (2 * Real.pi) ^ (-(d : ℝ) / 2) * ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (w.ofLp i) ^ 2) := by
    ext w
    rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d w)]
    unfold stdGaussDensity
    rw [← Real.exp_sum, EuclideanSpace.norm_sq_eq]
    simp only [Real.norm_eq_abs, sq_abs]
    rw [mul_left_comm, ← Real.exp_add]
    congr 2
    rw [← Finset.mul_sum]
    ring
  have h1d : Integrable (fun t : ℝ => Real.exp (-(1 / 4 : ℝ) * t ^ 2)) volume :=
    integrable_exp_neg_mul_sq (by norm_num)
  have hpi : Integrable (fun x : Fin d → ℝ => ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (x i) ^ 2)) volume :=
    Integrable.fintype_prod (f := fun (_ : Fin d) (t : ℝ) => Real.exp (-(1 / 4 : ℝ) * t ^ 2)) (fun _ => h1d)
  have hmp : MeasurePreserving (WithLp.ofLp : EuclideanSpace ℝ (Fin d) → Fin d → ℝ) volume volume :=
    PiLp.volume_preserving_ofLp (Fin d)
  have hcomp := (hmp.integrable_comp_of_integrable hpi).const_mul ((2 * Real.pi) ^ (-(d : ℝ) / 2))
  simpa [heq] using hcomp

lemma stdGauss_integral_exp_quarter_norm_sq (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), Real.exp (‖w‖ ^ 2 / 4) ∂(stdGauss d) = (2 : ℝ) ^ ((d : ℝ) / 2) := by
  rw [integral_stdGauss_eq_volume]
  have heq : (fun w : EuclideanSpace ℝ (Fin d) => stdGaussDensity d w • Real.exp (‖w‖ ^ 2 / 4)) =
      fun w => (2 * Real.pi) ^ (-(d : ℝ) / 2) * ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (w.ofLp i) ^ 2) := by
    ext w
    simp only [smul_eq_mul]
    unfold stdGaussDensity
    rw [← Real.exp_sum, EuclideanSpace.norm_sq_eq]
    simp only [Real.norm_eq_abs, sq_abs]
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    rw [← Finset.mul_sum]
    ring
  rw [heq, integral_const_mul]
  have hmp : MeasurePreserving (WithLp.ofLp : EuclideanSpace ℝ (Fin d) → Fin d → ℝ) volume volume :=
    PiLp.volume_preserving_ofLp (Fin d)
  have hprod_int : ∫ w : EuclideanSpace ℝ (Fin d), ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (w.ofLp i) ^ 2) ∂volume =
      ∫ x : Fin d → ℝ, ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (x i) ^ 2) ∂(Measure.pi fun _ : Fin d => (volume : Measure ℝ)) := by
    have hcont_p : Continuous (fun x : Fin d → ℝ => ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (x i) ^ 2)) :=
      continuous_finsetProd Finset.univ fun i _ =>
        Real.continuous_exp.comp (continuous_const.mul ((continuous_apply i).pow 2))
    have he := MeasureTheory.integral_map (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
      (f := fun x : Fin d → ℝ => ∏ i : Fin d, Real.exp (-(1 / 4 : ℝ) * (x i) ^ 2))
      hmp.measurable.aemeasurable hcont_p.aestronglyMeasurable
    rw [hmp.map_eq] at he
    exact he.symm
  rw [hprod_int, MeasureTheory.integral_fintype_prod_eq_prod
    (f := fun (_ : Fin d) (t : ℝ) => Real.exp (-(1 / 4 : ℝ) * t ^ 2))]
  simp only [integral_gaussian, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have h2pi : 0 < 2 * Real.pi := by positivity
  have h4pi : Real.pi / (1 / 4 : ℝ) = 2 * (2 * Real.pi) := by ring
  rw [h4pi, Real.sqrt_mul (by norm_num), mul_pow, Real.sqrt_eq_rpow, Real.sqrt_eq_rpow,
    ← Real.rpow_natCast, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
    ← Real.rpow_mul h2pi.le]
  have hmul : (2 * Real.pi) ^ (-(d : ℝ) / 2) * ((2 : ℝ) ^ (1 / 2 * (d : ℝ)) * (2 * Real.pi) ^ (1 / 2 * (d : ℝ))) =
      ((2 * Real.pi) ^ (-(d : ℝ) / 2) * (2 * Real.pi) ^ ((d : ℝ) / 2)) * (2 : ℝ) ^ ((d : ℝ) / 2) := by
    ring_nf
  rw [hmul, ← Real.rpow_add h2pi, show -(d : ℝ) / 2 + (d : ℝ) / 2 = 0 by ring,
    Real.rpow_zero, one_mul]

/-- Elementary bound: for any `k : ℕ` and `t ≥ 0`, `t^k ≤ (4k+4)^k * exp(t^2 / 4)`. -/
lemma pow_le_const_mul_exp_quarter_sq (k : ℕ) {t : ℝ} (ht : 0 ≤ t) :
    t ^ k ≤ (4 * (k : ℝ) + 4) ^ k * Real.exp (t ^ 2 / 4) := by
  by_cases h1 : t ≤ 1
  · have hpow : t ^ k ≤ 1 := pow_le_one₀ ht h1
    have hc : (1 : ℝ) ≤ (4 * (k : ℝ) + 4) ^ k :=
      one_le_pow₀ (by linarith [Nat.cast_nonneg (α := ℝ) k])
    have hexp : 1 ≤ Real.exp (t ^ 2 / 4) := Real.one_le_exp (by positivity)
    calc t ^ k ≤ 1 := hpow
      _ ≤ (4 * (k : ℝ) + 4) ^ k * Real.exp (t ^ 2 / 4) := by nlinarith
  · push Not at h1
    have h2 : t ≤ t ^ 2 := by nlinarith
    have hpow : t ^ k ≤ (t ^ 2) ^ k := pow_le_pow_left₀ ht h2 k
    have hexp_pow : (t ^ 2 / 4) ^ k / (Nat.factorial k : ℝ) ≤ Real.exp (t ^ 2 / 4) :=
      Real.pow_div_factorial_le_exp (t ^ 2 / 4) (by positivity) k
    have hfact_le : (Nat.factorial k : ℝ) ≤ (k + 1 : ℝ) ^ k := by
      exact_mod_cast (show Nat.factorial k ≤ (k + 1) ^ k by
        calc Nat.factorial k ≤ k ^ k := Nat.factorial_le_pow k
          _ ≤ (k + 1) ^ k := Nat.pow_le_pow_left (Nat.le_succ k) k)
    have hfac_pos : (0 : ℝ) < Nat.factorial k := by positivity
    have hstep : (t ^ 2 / 4) ^ k ≤ (k + 1 : ℝ) ^ k * Real.exp (t ^ 2 / 4) := by
      have := (div_le_iff₀ hfac_pos).mp hexp_pow
      calc (t ^ 2 / 4) ^ k ≤ Real.exp (t ^ 2 / 4) * (Nat.factorial k : ℝ) := this
        _ ≤ Real.exp (t ^ 2 / 4) * (k + 1 : ℝ) ^ k :=
            mul_le_mul_of_nonneg_left hfact_le (Real.exp_pos _).le
        _ = (k + 1 : ℝ) ^ k * Real.exp (t ^ 2 / 4) := mul_comm _ _
    calc t ^ k ≤ (t ^ 2) ^ k := hpow
      _ = 4 ^ k * (t ^ 2 / 4) ^ k := by rw [← mul_pow]; ring_nf
      _ ≤ 4 ^ k * ((k + 1 : ℝ) ^ k * Real.exp (t ^ 2 / 4)) :=
          mul_le_mul_of_nonneg_left hstep (by positivity)
      _ = (4 * (k : ℝ) + 4) ^ k * Real.exp (t ^ 2 / 4) := by
          rw [← mul_assoc, ← mul_pow]; ring_nf

lemma stdGauss_integrable_norm_pow (d k : ℕ) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ k) (stdGauss d) := by
  refine Integrable.mono' ((stdGauss_integrable_exp_quarter_norm_sq d).const_mul ((4 * (k : ℝ) + 4) ^ k))
    (continuous_norm.pow k).aestronglyMeasurable ?_
  filter_upwards with w
  rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (norm_nonneg w) k)]
  exact pow_le_const_mul_exp_quarter_sq k (norm_nonneg w)

lemma stdGauss_integral_inner {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    ∫ w, inner ℝ u w ∂(stdGauss d) = 0 := by
  have h := integral_strongDual_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (innerSL ℝ u)
  simpa [innerSL_apply_apply] using h

lemma stdGauss_integral_inner_sq {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    ∫ w, (inner ℝ u w) ^ 2 ∂(stdGauss d) = ‖u‖ ^ 2 := by
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ u w) :=
    (innerSL ℝ u).continuous.measurable
  have heq := MeasureTheory.integral_map (μ := stdGauss d) (f := fun y : ℝ => y ^ 2)
    hmeas.aemeasurable (continuous_pow 2).aestronglyMeasurable
  rw [stdGauss_map_inner u] at heq
  rw [← heq]
  have hvar := variance_id_gaussianReal (μ := 0) (v := Real.toNNReal (‖u‖ ^ 2))
  rw [variance_eq_integral (aemeasurable_id)] at hvar
  have hmean : ∫ x : ℝ, id x ∂gaussianReal 0 (Real.toNNReal (‖u‖ ^ 2)) = 0 :=
    integral_id_gaussianReal
  rw [hmean] at hvar
  simpa [Real.coe_toNNReal _ (sq_nonneg _)] using hvar

lemma stdGauss_integral_inner_mul {d : ℕ} (u v : EuclideanSpace ℝ (Fin d)) :
    ∫ w, inner ℝ u w * inner ℝ v w ∂(stdGauss d) = inner ℝ u v := by
  have hint_sq : ∀ a : EuclideanSpace ℝ (Fin d), Integrable (fun w => (inner ℝ a w) ^ 2) (stdGauss d) := fun a => by
    refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖a‖ ^ 2))
      ((innerSL ℝ a).continuous.pow 2).aestronglyMeasurable ?_
    filter_upwards with w
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have h1 := abs_real_inner_le_norm a w
    rw [← sq_abs (inner ℝ a w)]
    nlinarith [abs_nonneg (inner ℝ a w), norm_nonneg a, norm_nonneg w]
  have hpol : (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ u w * inner ℝ v w) =
      fun w => ((inner ℝ (u + v) w) ^ 2 - (inner ℝ u w) ^ 2 - (inner ℝ v w) ^ 2) / 2 := by
    ext w; rw [inner_add_left]; ring
  have h12 : Integrable (fun w => (inner ℝ (u + v) w) ^ 2 - (inner ℝ u w) ^ 2) (stdGauss d) :=
    (hint_sq (u + v)).sub (hint_sq u)
  rw [hpol, integral_div, integral_sub h12 (hint_sq v),
    integral_sub (hint_sq (u + v)) (hint_sq u),
    stdGauss_integral_inner_sq, stdGauss_integral_inner_sq, stdGauss_integral_inner_sq,
    norm_add_sq_real]
  ring

lemma stdGauss_integral_norm_sq (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), ‖w‖ ^ 2 ∂(stdGauss d) = d := by
  have heq : (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ 2) =
      fun w => ∑ i : Fin d, (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) ^ 2 := by
    ext w
    rw [EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [EuclideanSpace.inner_single_left]
  rw [heq, integral_finsetSum]
  · have hnorm1 : ∀ i : Fin d, ‖EuclideanSpace.single i (1 : ℝ)‖ ^ 2 = 1 := fun i => by
      rw [EuclideanSpace.norm_sq_eq]; simp
    simp_rw [stdGauss_integral_inner_sq, hnorm1]
    simp
  · intro i _
    refine Integrable.mono' (stdGauss_integrable_norm_pow d 2)
      ((innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).continuous.pow 2).aestronglyMeasurable ?_
    filter_upwards with w
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have hb1 : ‖EuclideanSpace.single i (1 : ℝ)‖ = 1 := by
      have hsq : ‖EuclideanSpace.single i (1 : ℝ)‖ ^ 2 = 1 := by
        rw [EuclideanSpace.norm_sq_eq]; simp
      nlinarith [norm_nonneg (EuclideanSpace.single i (1 : ℝ))]
    have hle : |inner ℝ (EuclideanSpace.single i (1 : ℝ)) w| ≤ ‖w‖ := by
      simpa [hb1] using abs_real_inner_le_norm (EuclideanSpace.single i (1 : ℝ)) w
    rw [← sq_abs (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w)]
    nlinarith [abs_nonneg (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w)]

/-- Elementary Cauchy–Schwarz on a probability measure: `(∫ f)^2 ≤ ∫ f^2`. -/
lemma sq_integral_le_integral_sq {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {f : Ω → ℝ} (hf1 : Integrable f P)
    (hf2 : Integrable (fun ω => f ω ^ 2) P) :
    (∫ ω, f ω ∂P) ^ 2 ≤ ∫ ω, f ω ^ 2 ∂P := by
  set c := ∫ ω, f ω ∂P
  have hint_sub : Integrable (fun ω => f ω ^ 2 - 2 * c * f ω) P :=
    hf2.sub (hf1.const_mul (2 * c))
  have hnn : 0 ≤ ∫ ω, (f ω ^ 2 - 2 * c * f ω + c ^ 2) ∂P :=
    integral_nonneg_of_ae (Filter.Eventually.of_forall fun ω => by
      dsimp only [Pi.zero_apply]; nlinarith [sq_nonneg (f ω - c)])
  rw [integral_add hint_sub (integrable_const _), integral_sub hf2 (hf1.const_mul _),
    integral_const_mul, integral_const, probReal_univ, one_smul] at hnn
  dsimp [c] at hnn
  linarith

lemma stdGauss_integral_norm_le (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), ‖w‖ ∂(stdGauss d) ≤ Real.sqrt d := by
  have hsq : (∫ w : EuclideanSpace ℝ (Fin d), ‖w‖ ∂(stdGauss d)) ^ 2 ≤ d := by
    have h := sq_integral_le_integral_sq
      ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp))
      (stdGauss_integrable_norm_pow d 2)
    simpa [stdGauss_integral_norm_sq d] using h
  exact Real.le_sqrt_of_sq_le hsq

lemma stdGauss_integral_abs_inner_le {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    ∫ w, |inner ℝ u w| ∂(stdGauss d) ≤ ‖u‖ := by
  have hhint1 : Integrable (fun w => |inner ℝ u w|) (stdGauss d) := by
    refine Integrable.mono' ((stdGauss_integrable_norm_pow d 1).const_mul ‖u‖)
      ((innerSL ℝ u).continuous.abs).aestronglyMeasurable ?_
    filter_upwards with w
    simpa [pow_one, Real.norm_eq_abs, abs_abs] using abs_real_inner_le_norm u w
  have hhint2 : Integrable (fun w => |inner ℝ u w| ^ 2) (stdGauss d) := by
    refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖u‖ ^ 2))
      (((innerSL ℝ u).continuous.abs).pow 2).aestronglyMeasurable ?_
    filter_upwards with w
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have h1 := abs_real_inner_le_norm u w
    nlinarith [abs_nonneg (inner ℝ u w), norm_nonneg u, norm_nonneg w]
  have hsq : (∫ w, |inner ℝ u w| ∂(stdGauss d)) ^ 2 ≤ ‖u‖ ^ 2 := by
    have h := sq_integral_le_integral_sq hhint1 hhint2
    have h2 : ∫ w, |inner ℝ u w| ^ 2 ∂(stdGauss d) = ‖u‖ ^ 2 := by
      have : (fun w => |inner ℝ u w| ^ 2) = fun w => (inner ℝ u w) ^ 2 := by
        ext w; rw [sq_abs]
      rw [this, stdGauss_integral_inner_sq]
    rw [h2] at h; exact h
  have hnn : 0 ≤ ∫ w, |inner ℝ u w| ∂(stdGauss d) :=
    integral_nonneg fun w => abs_nonneg _
  have habs := sq_le_sq.mp hsq
  rwa [abs_of_nonneg hnn, abs_of_nonneg (norm_nonneg u)] at habs

/-- Directional Gaussian tail bound: `P(|⟨u, W⟩| ≥ t) ≤ 2 exp(-t²/2)` for `‖u‖ ≤ 1`, `t ≥ 0`. -/
lemma stdGauss_prob_inner_ge {d : ℕ} {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1)
    {t : ℝ} (ht : 0 ≤ t) :
    (stdGauss d {w | t ≤ |inner ℝ u w|}).toReal ≤ 2 * Real.exp (-t ^ 2 / 2) := by
  have hone_side : ∀ v : EuclideanSpace ℝ (Fin d), ‖v‖ ≤ 1 →
      (stdGauss d {w | t ≤ inner ℝ v w}).toReal ≤ Real.exp (-t ^ 2 / 2) := by
    intro v hv
    have hmark := mul_meas_ge_le_integral_of_nonneg
      (μ := stdGauss d) (f := fun w => Real.exp (inner ℝ (t • v) w))
      (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)
      (stdGauss_integrable_exp_inner (t • v)) (Real.exp (t ^ 2))
    rw [stdGauss_integral_exp_inner (t • v)] at hmark
    have hsub : {w : EuclideanSpace ℝ (Fin d) | t ≤ inner ℝ v w} ⊆
        {w | Real.exp (t ^ 2) ≤ Real.exp (inner ℝ (t • v) w)} := by
      intro w hw
      simp only [mem_ofPred_eq, real_inner_smul_left] at hw ⊢
      exact Real.exp_le_exp.mpr (by nlinarith)
    have hmeas_le : (stdGauss d {w | t ≤ inner ℝ v w}).toReal ≤
        (stdGauss d {w | Real.exp (t ^ 2) ≤ Real.exp (inner ℝ (t • v) w)}).toReal :=
      ENNReal.toReal_mono (measure_ne_top (stdGauss d) _) (measure_mono hsub)
    have hdiv : (stdGauss d {w | Real.exp (t ^ 2) ≤ Real.exp (inner ℝ (t • v) w)}).toReal ≤
        Real.exp (‖t • v‖ ^ 2 / 2) / Real.exp (t ^ 2) := by
      rw [le_div_iff₀' (Real.exp_pos _)]
      exact hmark
    have hnorm : ‖t • v‖ ^ 2 ≤ t ^ 2 := by
      rw [norm_smul, Real.norm_of_nonneg ht, mul_pow]
      exact mul_le_of_le_one_right (sq_nonneg t) (by nlinarith [norm_nonneg v])
    calc (stdGauss d {w | t ≤ inner ℝ v w}).toReal
        ≤ Real.exp (‖t • v‖ ^ 2 / 2) / Real.exp (t ^ 2) := le_trans hmeas_le hdiv
      _ = Real.exp (‖t • v‖ ^ 2 / 2 - t ^ 2) := (Real.exp_sub _ _).symm
      _ ≤ Real.exp (-t ^ 2 / 2) := Real.exp_le_exp.mpr (by linarith)
  have hunion : {w : EuclideanSpace ℝ (Fin d) | t ≤ |inner ℝ u w|} ⊆
      {w | t ≤ inner ℝ u w} ∪ {w | t ≤ inner ℝ (-u) w} := by
    intro w hw
    simp only [mem_ofPred_eq, mem_union, inner_neg_left] at hw ⊢
    rcases le_abs.mp hw with h | h
    · exact Or.inl h
    · exact Or.inr (by linarith)
  calc (stdGauss d {w | t ≤ |inner ℝ u w|}).toReal
      ≤ (stdGauss d ({w | t ≤ inner ℝ u w} ∪ {w | t ≤ inner ℝ (-u) w})).toReal :=
        ENNReal.toReal_mono (measure_ne_top (stdGauss d) _) (measure_mono hunion)
    _ ≤ (stdGauss d {w | t ≤ inner ℝ u w} + stdGauss d {w | t ≤ inner ℝ (-u) w}).toReal :=
        ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨measure_ne_top (stdGauss d) _, measure_ne_top (stdGauss d) _⟩)
          (measure_union_le _ _)
    _ = (stdGauss d {w | t ≤ inner ℝ u w}).toReal + (stdGauss d {w | t ≤ inner ℝ (-u) w}).toReal :=
        ENNReal.toReal_add (measure_ne_top (stdGauss d) _) (measure_ne_top (stdGauss d) _)
    _ ≤ Real.exp (-t ^ 2 / 2) + Real.exp (-t ^ 2 / 2) :=
        add_le_add (hone_side u hu) (hone_side (-u) (by simpa using hu))
    _ = 2 * Real.exp (-t ^ 2 / 2) := by ring

/-- Radial Gaussian tail bound: `P(‖W‖ ≥ t) ≤ 2^{d/2} exp(-t²/4)` for `t ≥ 0`. -/
lemma stdGauss_prob_norm_ge {d : ℕ} {t : ℝ} (ht : 0 ≤ t) :
    (stdGauss d {w : EuclideanSpace ℝ (Fin d) | t ≤ ‖w‖}).toReal ≤
      (2 : ℝ) ^ ((d : ℝ) / 2) * Real.exp (-t ^ 2 / 4) := by
  have hmark := mul_meas_ge_le_integral_of_nonneg
    (μ := stdGauss d) (f := fun w : EuclideanSpace ℝ (Fin d) => Real.exp (‖w‖ ^ 2 / 4))
    (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)
    (stdGauss_integrable_exp_quarter_norm_sq d) (Real.exp (t ^ 2 / 4))
  rw [stdGauss_integral_exp_quarter_norm_sq d] at hmark
  have hsub : {w : EuclideanSpace ℝ (Fin d) | t ≤ ‖w‖} ⊆
      {w | Real.exp (t ^ 2 / 4) ≤ Real.exp (‖w‖ ^ 2 / 4)} := by
    intro w hw
    simp only [mem_ofPred_eq] at hw ⊢
    exact Real.exp_le_exp.mpr (by nlinarith)
  have hmeas_le := ENNReal.toReal_mono (measure_ne_top (stdGauss d) _) (measure_mono hsub)
  have hdiv : (stdGauss d {w | Real.exp (t ^ 2 / 4) ≤ Real.exp (‖w‖ ^ 2 / 4)}).toReal ≤
      (2 : ℝ) ^ ((d : ℝ) / 2) / Real.exp (t ^ 2 / 4) := by
    rw [le_div_iff₀' (Real.exp_pos _)]
    exact hmark
  calc (stdGauss d {w | t ≤ ‖w‖}).toReal
      ≤ (2 : ℝ) ^ ((d : ℝ) / 2) / Real.exp (t ^ 2 / 4) := le_trans hmeas_le hdiv
    _ = (2 : ℝ) ^ ((d : ℝ) / 2) * Real.exp (-t ^ 2 / 4) := by
        rw [div_eq_mul_inv, ← Real.exp_neg]; ring_nf

lemma stdGauss_prob_norm_ge_two_sqrt_d {d : ℕ} {L : ℝ} (hL : 0 ≤ L) :
    (stdGauss d {w : EuclideanSpace ℝ (Fin d) | 2 * Real.sqrt d * L ≤ ‖w‖}).toReal ≤
      Real.exp (-(d : ℝ) * (L ^ 2 - 1)) := by
  have ht : 0 ≤ 2 * Real.sqrt d * L := by positivity
  have h := stdGauss_prob_norm_ge (d := d) ht
  have hsq : -(2 * Real.sqrt d * L) ^ 2 / 4 = -(d : ℝ) * L ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)]; ring
  rw [hsq] at h
  have h2le : (2 : ℝ) ^ ((d : ℝ) / 2) ≤ Real.exp (d : ℝ) := by
    have hlog2 : Real.log 2 ≤ 1 := by
      have : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
      exact (Real.log_le_iff_le_exp (by norm_num)).mpr this
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact Real.exp_le_exp.mpr (by nlinarith [Nat.cast_nonneg (α := ℝ) d])
  calc (stdGauss d {w | 2 * Real.sqrt d * L ≤ ‖w‖}).toReal
      ≤ (2 : ℝ) ^ ((d : ℝ) / 2) * Real.exp (-(d : ℝ) * L ^ 2) := h
    _ ≤ Real.exp (d : ℝ) * Real.exp (-(d : ℝ) * L ^ 2) :=
        mul_le_mul_of_nonneg_right h2le (Real.exp_pos _).le
    _ = Real.exp (-(d : ℝ) * (L ^ 2 - 1)) := by rw [← Real.exp_add]; congr 1; ring

end StdGauss

section GaussianSmoothing

variable {d : ℕ}

/-- Polynomial growth predicate for measurable functions on `ℝ^d`. -/
def HasPolyGrowth (φ : EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  Measurable φ ∧ ∃ (C : ℝ) (k : ℕ), 0 ≤ C ∧ ∀ x, |φ x| ≤ C * (1 + ‖x‖) ^ k

lemma hasPolyGrowth_of_lipschitz {φ : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖) : HasPolyGrowth φ := by
  have hcont : Continuous φ := by
    rw [Metric.continuous_iff]
    intro x ε hε
    refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]
    have h1 := hlip y x
    rw [dist_eq_norm] at hy
    calc |φ y - φ x| ≤ K * ‖y - x‖ := h1
      _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
      _ < (K + 1) * (ε / (K + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
      _ = ε := mul_div_cancel₀ ε (by positivity)
  refine ⟨hcont.measurable, max |φ 0| K, 1, le_trans (abs_nonneg _) (le_max_left _ _), fun x => ?_⟩
  have h0 := hlip x 0
  rw [sub_zero] at h0
  have htri : |φ x| ≤ |φ 0| + K * ‖x‖ := by
    have := abs_sub_abs_le_abs_sub (φ x) (φ 0)
    linarith
  have h1 : |φ 0| ≤ max |φ 0| K := le_max_left _ _
  have h2 : K ≤ max |φ 0| K := le_max_right _ _
  simp only [pow_one]
  nlinarith [norm_nonneg x]

lemma hasPolyGrowth_of_bounded {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hmeas : Measurable φ)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ x, |φ x| ≤ C) : HasPolyGrowth φ :=
  ⟨hmeas, C, 0, hC, fun x => by simpa using hbd x⟩

/-- Gaussian smoothing `G(z) = E[φ(z + W)]`. -/
noncomputable def gaussSmooth (φ : EuclideanSpace ℝ (Fin d) → ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, φ (z + w) ∂(stdGauss d)

/-- Gaussian smoothing gradient `∇G(z) = E[W φ(z + W)]`. -/
noncomputable def gaussGrad (φ : EuclideanSpace ℝ (Fin d) → ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∫ w, φ (z + w) • w ∂(stdGauss d)

/-- Gaussian smoothing Hessian bilinear form `D²G(z)(u, v) = E[φ(z + W) (⟨u, W⟩⟨v, W⟩ - ⟨u, v⟩)]`. -/
noncomputable def gaussHessBilin (φ : EuclideanSpace ℝ (Fin d) → ℝ)
    (z u v : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, φ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v) ∂(stdGauss d)

lemma integrable_pow_one_add_norm (d k : ℕ) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) => (1 + ‖w‖) ^ k) (stdGauss d) := by
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => (1 + ‖w‖) ^ k) :=
    (continuous_const.add continuous_norm).pow k |>.measurable
  refine Integrable.mono' (((integrable_const (1 : ℝ)).add (stdGauss_integrable_norm_pow d k)).const_mul ((2 : ℝ) ^ k))
    hmeas.aestronglyMeasurable ?_
  filter_upwards with w
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have hle : 1 + ‖w‖ ≤ 2 * max 1 ‖w‖ := by
    rcases le_total 1 ‖w‖ with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith
  calc (1 + ‖w‖) ^ k ≤ (2 * max 1 ‖w‖) ^ k := pow_le_pow_left₀ (by positivity) hle k
    _ = 2 ^ k * (max 1 ‖w‖) ^ k := mul_pow _ _ _
    _ ≤ 2 ^ k * (1 + ‖w‖ ^ k) := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        rcases le_total 1 ‖w‖ with h | h
        · rw [max_eq_right h]; linarith
        · rw [max_eq_left h]; simp [pow_nonneg (norm_nonneg w) k]

lemma integrable_hasPolyGrowth_shift {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (z : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => φ (z + w)) (stdGauss d) := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
  have h1 : ∀ w : EuclideanSpace ℝ (Fin d),
      |φ (z + w)| ≤ C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := fun w => by
    have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
      have := norm_add_le z w
      nlinarith [norm_nonneg z, norm_nonneg w]
    calc |φ (z + w)| ≤ C * (1 + ‖z + w‖) ^ k := hbd (z + w)
      _ ≤ C * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
      _ = C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
  refine Integrable.mono' ((integrable_pow_one_add_norm d k).const_mul (C * (1 + ‖z‖) ^ k))
    (hmeas.comp (continuous_const.add continuous_id).measurable).aestronglyMeasurable ?_
  filter_upwards with w
  simpa [Real.norm_eq_abs] using h1 w

lemma integrable_hasPolyGrowth_smul_id {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (z : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => φ (z + w) • w) (stdGauss d) := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
  have hmeas_g : Measurable (fun w : EuclideanSpace ℝ (Fin d) => φ (z + w) • w) :=
    (hmeas.comp (continuous_const.add continuous_id).measurable).smul measurable_id
  refine Integrable.mono' ((integrable_pow_one_add_norm d (k + 1)).const_mul (C * (1 + ‖z‖) ^ k))
    hmeas_g.aestronglyMeasurable ?_
  filter_upwards with w
  rw [norm_smul, Real.norm_eq_abs]
  have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
    have := norm_add_le z w; nlinarith [norm_nonneg z, norm_nonneg w]
  calc |φ (z + w)| * ‖w‖
      ≤ C * (1 + ‖z + w‖) ^ k * (1 + ‖w‖) :=
        mul_le_mul (hbd (z + w)) (by linarith) (norm_nonneg w) (by positivity)
    _ ≤ C * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k * (1 + ‖w‖) := by
        refine mul_le_mul_of_nonneg_right ?_ (by positivity)
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
    _ = C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ (k + 1) := by rw [mul_pow, pow_succ]; ring

/-- Elementary bound: for `‖z - z₀‖ ≤ 1`, `exp(-‖y - z‖² / 2) ≤ exp(1/2) exp(-‖y - z₀‖² / 4)`. -/
private lemma exp_neg_half_norm_sub_le (z₀ z y : EuclideanSpace ℝ (Fin d)) (hz : ‖z - z₀‖ ≤ 1) :
    Real.exp (-‖y - z‖ ^ 2 / 2) ≤ Real.exp (1 / 2) * Real.exp (-‖y - z₀‖ ^ 2 / 4) := by
  have htri : ‖y - z₀‖ ≤ ‖y - z‖ + ‖z - z₀‖ := by
    have heq : y - z₀ = (y - z) + (z - z₀) := by abel
    rw [heq]; exact norm_add_le _ _
  have hsq1 : ‖y - z₀‖ ^ 2 ≤ (‖y - z‖ + ‖z - z₀‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) htri 2
  have hsq2 : ‖z - z₀‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg (z - z₀)]
  have hsq : ‖y - z₀‖ ^ 2 ≤ 2 * ‖y - z‖ ^ 2 + 2 := by
    nlinarith [sq_nonneg (‖y - z‖ - ‖z - z₀‖)]
  rw [← Real.exp_add]
  exact Real.exp_le_exp.mpr (by linarith)

/-- Integrability of `(1 + ‖y‖)^m * exp(-‖y - z₀‖² / 4)` against Lebesgue measure on `ℝ^d`. -/
private lemma integrable_poly_exp_quarter_volume (d m : ℕ) (z₀ : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun y : EuclideanSpace ℝ (Fin d) =>
      (1 + ‖y‖) ^ m * Real.exp (-‖y - z₀‖ ^ 2 / 4)) volume := by
  have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
      (1 + ‖w‖) ^ m * Real.exp (-‖w‖ ^ 2 / 4)) volume := by
    have hint_g : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-‖w‖ ^ 2 / 8)) volume := by
      have h1d : Integrable (fun t : ℝ => Real.exp (-(1 / 8 : ℝ) * t ^ 2)) volume :=
        integrable_exp_neg_mul_sq (by norm_num)
      have hpi : Integrable (fun x : Fin d → ℝ => ∏ i : Fin d, Real.exp (-(1 / 8 : ℝ) * (x i) ^ 2)) volume :=
        Integrable.fintype_prod (f := fun (_ : Fin d) (t : ℝ) => Real.exp (-(1 / 8 : ℝ) * t ^ 2)) (fun _ => h1d)
      have hmp : MeasurePreserving (WithLp.ofLp : EuclideanSpace ℝ (Fin d) → Fin d → ℝ) volume volume :=
        PiLp.volume_preserving_ofLp (Fin d)
      refine (hmp.integrable_comp_of_integrable hpi).congr (Filter.Eventually.of_forall fun w => ?_)
      dsimp only [Function.comp_apply]
      rw [← Real.exp_sum, EuclideanSpace.norm_sq_eq]
      simp only [Real.norm_eq_abs, sq_abs, ← Finset.mul_sum]
      congr 1; ring
    refine Integrable.mono' (hint_g.const_mul (2 * (8 * (m : ℝ) + 8) ^ m * 2 ^ m))
      (((continuous_const.add continuous_norm).pow m).mul
        (Real.continuous_exp.comp (((continuous_norm.pow 2).neg).div_const 4))).aestronglyMeasurable ?_
    filter_upwards with w
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have hle : 1 + ‖w‖ ≤ 2 * max 1 ‖w‖ := by
      rcases le_total 1 ‖w‖ with h | h
      · rw [max_eq_right h]; linarith
      · rw [max_eq_left h]; linarith
    have hpow : (1 + ‖w‖) ^ m ≤ 2 ^ m * (1 + ‖w‖ ^ m) := by
      calc (1 + ‖w‖) ^ m ≤ (2 * max 1 ‖w‖) ^ m := pow_le_pow_left₀ (by positivity) hle m
        _ = 2 ^ m * (max 1 ‖w‖) ^ m := mul_pow _ _ _
        _ ≤ 2 ^ m * (1 + ‖w‖ ^ m) := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            rcases le_total 1 ‖w‖ with h | h
            · rw [max_eq_right h]; linarith
            · rw [max_eq_left h]; simp [pow_nonneg (norm_nonneg w) m]
    have h2 : ‖w‖ ^ m ≤ (8 * (m : ℝ) + 8) ^ m * Real.exp (‖w‖ ^ 2 / 8) := by
      have h' := pow_le_const_mul_exp_quarter_sq m (t := ‖w‖ / Real.sqrt 2) (by positivity)
      have hdiv : (‖w‖ / Real.sqrt 2) ^ 2 / 4 = ‖w‖ ^ 2 / 8 := by
        rw [div_pow, Real.sq_sqrt (by norm_num)]; ring
      rw [hdiv, div_pow] at h'
      have hsq2 : (Real.sqrt 2) ^ m ≤ 2 ^ m :=
        pow_le_pow_left₀ (Real.sqrt_nonneg 2) (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) m
      have hmul := (div_le_iff₀ (by positivity : 0 < (Real.sqrt 2) ^ m)).mp h'
      calc ‖w‖ ^ m ≤ (4 * (m : ℝ) + 4) ^ m * Real.exp (‖w‖ ^ 2 / 8) * (Real.sqrt 2) ^ m := hmul
        _ ≤ (4 * (m : ℝ) + 4) ^ m * Real.exp (‖w‖ ^ 2 / 8) * 2 ^ m :=
            mul_le_mul_of_nonneg_left hsq2 (by positivity)
        _ = (8 * (m : ℝ) + 8) ^ m * Real.exp (‖w‖ ^ 2 / 8) := by
            rw [mul_right_comm, ← mul_pow]; ring_nf
    have hc1 : (1 : ℝ) ≤ (8 * (m : ℝ) + 8) ^ m :=
      one_le_pow₀ (by linarith [Nat.cast_nonneg (α := ℝ) m])
    have hexp1 : 1 ≤ Real.exp (‖w‖ ^ 2 / 8) := Real.one_le_exp (by positivity)
    have hsum : 1 + ‖w‖ ^ m ≤ 2 * (8 * (m : ℝ) + 8) ^ m * Real.exp (‖w‖ ^ 2 / 8) := by nlinarith
    have hcombine : (1 + ‖w‖) ^ m * Real.exp (-‖w‖ ^ 2 / 4) ≤
        2 * (8 * (m : ℝ) + 8) ^ m * 2 ^ m * (Real.exp (‖w‖ ^ 2 / 8) * Real.exp (-‖w‖ ^ 2 / 4)) := by
      have hmul := mul_le_mul_of_nonneg_right (le_trans hpow (mul_le_mul_of_nonneg_left hsum (by positivity)))
        (Real.exp_pos (-‖w‖ ^ 2 / 4)).le
      linarith
    have hexp_eq : Real.exp (‖w‖ ^ 2 / 8) * Real.exp (-‖w‖ ^ 2 / 4) = Real.exp (-‖w‖ ^ 2 / 8) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [hexp_eq] at hcombine
    exact hcombine
  have hshift : Integrable (fun y : EuclideanSpace ℝ (Fin d) =>
      (1 + ‖y - z₀‖) ^ m * Real.exp (-‖y - z₀‖ ^ 2 / 4)) volume :=
    h1.comp_sub_right z₀
  refine Integrable.mono' (hshift.const_mul ((1 + ‖z₀‖) ^ m))
    (((continuous_const.add continuous_norm).pow m).mul
      (Real.continuous_exp.comp ((((continuous_id.sub continuous_const).norm.pow 2).neg).div_const 4))).aestronglyMeasurable ?_
  filter_upwards with y
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have htri : 1 + ‖y‖ ≤ (1 + ‖z₀‖) * (1 + ‖y - z₀‖) := by
    have : ‖y‖ ≤ ‖y - z₀‖ + ‖z₀‖ := by
      have he : y = (y - z₀) + z₀ := by abel
      conv_lhs => rw [he]
      exact norm_add_le _ _
    nlinarith [norm_nonneg z₀, norm_nonneg (y - z₀)]
  calc (1 + ‖y‖) ^ m * Real.exp (-‖y - z₀‖ ^ 2 / 4)
      ≤ ((1 + ‖z₀‖) * (1 + ‖y - z₀‖)) ^ m * Real.exp (-‖y - z₀‖ ^ 2 / 4) :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) htri m) (Real.exp_pos _).le
    _ = (1 + ‖z₀‖) ^ m * ((1 + ‖y - z₀‖) ^ m * Real.exp (-‖y - z₀‖ ^ 2 / 4)) := by
        rw [mul_pow]; ring

private lemma hasFDerivAt_norm_sq_euc_gt (w : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun u : EuclideanSpace ℝ (Fin d) => ‖u‖ ^ 2) ((2 : ℝ) • innerSL ℝ w) w := by
  rw [hasFDerivAt_iff_isLittleO_nhds_zero]
  refine Asymptotics.IsLittleO.of_bound fun c hc => ?_
  filter_upwards [Metric.ball_mem_nhds (0 : EuclideanSpace ℝ (Fin d)) hc] with h hh
  have hhlt : ‖h‖ < c := by simpa [Metric.mem_ball, dist_zero_right] using hh
  have hexp : ‖w + h‖ ^ 2 - ‖w‖ ^ 2 - ((2 : ℝ) • innerSL ℝ w) h = ‖h‖ ^ 2 := by
    rw [norm_add_sq_real, smul_apply, innerSL_apply_apply, smul_eq_mul]; ring
  rw [hexp, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  nlinarith [norm_nonneg h]

/-- Fréchet derivative of `z ↦ stdGaussDensity d (y - z)` is `stdGaussDensity d (y - z) • innerSL ℝ (y - z)`. -/
private lemma hasFDerivAt_stdGaussDensity_sub (y z : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun z' => stdGaussDensity d (y - z'))
      (stdGaussDensity d (y - z) • innerSL ℝ (y - z)) z := by
  have hsub : HasFDerivAt (fun z' : EuclideanSpace ℝ (Fin d) => y - z')
      (-ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z := by
    have := (hasFDerivAt_const (𝕜 := ℝ) y z).sub (hasFDerivAt_id (𝕜 := ℝ) z)
    exact this.congr_fderiv (by ext v; simp)
  have hnsq : HasFDerivAt (fun u : EuclideanSpace ℝ (Fin d) => -‖u‖ ^ 2 / 2)
      ((-1 : ℝ) • innerSL ℝ (y - z)) (y - z) := by
    have hnorm := hasFDerivAt_norm_sq_euc_gt (y - z)
    have h2 := hnorm.const_mul (-(1 / 2 : ℝ))
    have hfun : (fun u : EuclideanSpace ℝ (Fin d) => -(1 / 2 : ℝ) * ‖u‖ ^ 2) =
        fun u => -‖u‖ ^ 2 / 2 := by ext u; ring
    rw [hfun] at h2
    exact h2.congr_fderiv (by
      ext v
      simp only [smul_apply, innerSL_apply_apply, smul_eq_mul]
      ring)
  have hexp := (Real.hasDerivAt_exp (-‖y - z‖ ^ 2 / 2)).comp_hasFDerivAt z (hnsq.comp z hsub)
  have hmul := hexp.const_mul ((2 * Real.pi) ^ (-(d : ℝ) / 2))
  exact hmul.congr_fderiv (by
    ext v
    unfold stdGaussDensity
    simp only [smul_apply, ContinuousLinearMap.comp_apply, neg_apply,
      ContinuousLinearMap.id_apply, innerSL_apply_apply, smul_eq_mul, inner_neg_right]
    ring)

/-- Exact 1st Fréchet derivative of Gaussian smoothing `gaussSmooth φ` at every `z : ℝ^d`. -/
theorem hasFDerivAt_gaussSmooth {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (z : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (gaussSmooth φ) (innerSL ℝ (gaussGrad φ z)) z := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
  have hcov : ∀ x : EuclideanSpace ℝ (Fin d),
      gaussSmooth φ x = ∫ y, φ y * stdGaussDensity d (y - x) ∂volume := by
    intro x
    unfold gaussSmooth
    rw [integral_stdGauss_eq_volume]
    have htr := integral_add_left_eq_self
      (fun y => φ y * stdGaussDensity d (y - x)) x (μ := volume)
    rw [← htr]
    congr 1; ext w
    simp only [add_sub_cancel_left, smul_eq_mul, mul_comm]
  rw [show gaussSmooth φ = fun x => ∫ y, φ y * stdGaussDensity d (y - x) ∂volume from funext hcov]
  let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ :=
    fun x y => φ y * stdGaussDensity d (y - x)
  let F' : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ :=
    fun x y => (φ y * stdGaussDensity d (y - x)) • innerSL ℝ (y - x)
  have hdiff_pt : ∀ y x, HasFDerivAt (fun x' => F x' y) (F' x y) x := fun y x => by
    have h1 := (hasFDerivAt_stdGaussDensity_sub y x).const_mul (φ y)
    exact h1.congr_fderiv (by
      ext v; simp [F', smul_apply, innerSL_apply_apply, smul_eq_mul]; ring)
  have hF_meas : ∀ x, AEStronglyMeasurable (F x) volume := fun x =>
    (hmeas.mul ((continuous_stdGaussDensity d).measurable.comp
      (measurable_id.sub measurable_const))).aestronglyMeasurable
  have hF'_meas : AEStronglyMeasurable (F' z) volume := by
    have h1 : Measurable (fun y => φ y * stdGaussDensity d (y - z)) :=
      hmeas.mul ((continuous_stdGaussDensity d).measurable.comp (measurable_id.sub measurable_const))
    have h2 : Continuous (fun y : EuclideanSpace ℝ (Fin d) => innerSL ℝ (y - z)) :=
      (innerSL ℝ).continuous.comp (continuous_id.sub continuous_const)
    exact (h1.smul h2.measurable).aestronglyMeasurable
  have hF_int : Integrable (F z) volume := by
    have htr := (integrable_hasPolyGrowth_shift ⟨hmeas, C, k, hC, hbd⟩ z)
    rw [stdGauss_eq_withDensity, integrable_withDensity_iff
      ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at htr
    have htr2 : Integrable (fun w => φ (z + w) * stdGaussDensity d w) volume :=
      htr.congr (Filter.Eventually.of_forall fun w => by
        dsimp only; rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d w)])
    have hsh := htr2.comp_sub_right z
    exact hsh.congr (Filter.Eventually.of_forall fun y => by
      simp [F, add_sub_cancel])
  let Cbd : ℝ := C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * (1 + ‖z‖ + 1)
  let bound : EuclideanSpace ℝ (Fin d) → ℝ :=
    fun y => Cbd * ((1 + ‖y‖) ^ (k + 1) * Real.exp (-‖y - z‖ ^ 2 / 4))
  have hbound_int : Integrable bound volume :=
    (integrable_poly_exp_quarter_volume d (k + 1) z).const_mul Cbd
  have h_bound : ∀ᵐ y ∂volume, ∀ x ∈ Metric.closedBall z 1, ‖F' x y‖ ≤ bound y := by
    filter_upwards with y x hx
    have hxz : ‖x - z‖ ≤ 1 := by simpa [Metric.mem_closedBall, dist_eq_norm] using hx
    have hnorm_in : ‖innerSL ℝ (y - x)‖ ≤ ‖y - x‖ :=
      ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun v => by
        rw [innerSL_apply_apply, Real.norm_eq_abs]
        exact abs_real_inner_le_norm (y - x) v
    have hyx : ‖y - x‖ ≤ (1 + ‖z‖ + 1) * (1 + ‖y‖) := by
      have h1 : ‖x‖ ≤ ‖z‖ + 1 := by
        have hx_eq : x = (x - z) + z := by abel
        calc ‖x‖ = ‖(x - z) + z‖ := congrArg norm hx_eq
          _ ≤ ‖x - z‖ + ‖z‖ := norm_add_le _ _
          _ ≤ ‖z‖ + 1 := by linarith
      have h2 : ‖y - x‖ ≤ ‖y‖ + ‖x‖ := norm_sub_le y x
      nlinarith [norm_nonneg y, norm_nonneg z]
    dsimp [F', bound, Cbd]
    rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_pos (stdGaussDensity_pos d (y - x))]
    have hdens := exp_neg_half_norm_sub_le z x y hxz
    have hdens2 : stdGaussDensity d (y - x) ≤
        (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by
      unfold stdGaussDensity
      have hpi : 0 < (2 * Real.pi) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
      calc (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (-‖y - x‖ ^ 2 / 2)
          ≤ (2 * Real.pi) ^ (-(d : ℝ) / 2) * (Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hdens hpi.le
        _ = (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by ring
    have h1 := mul_le_mul (hbd y) hdens2 (stdGaussDensity_nonneg d _) (by positivity)
    have h2 := mul_le_mul h1 (le_trans hnorm_in hyx) (norm_nonneg _) (by positivity)
    calc |φ y| * stdGaussDensity d (y - x) * ‖innerSL ℝ (y - x)‖
        ≤ C * (1 + ‖y‖) ^ k *
            ((2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) *
            ((1 + ‖z‖ + 1) * (1 + ‖y‖)) := h2
      _ = C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * (1 + ‖z‖ + 1) *
            ((1 + ‖y‖) ^ (k + 1) * Real.exp (-‖y - z‖ ^ 2 / 4)) := by rw [pow_succ]; ring
  have hderiv_int := hasFDerivAt_integral_of_dominated_of_fderiv_le
    (s := Metric.closedBall z 1) (Metric.closedBall_mem_nhds z zero_lt_one)
    (Filter.Eventually.of_forall hF_meas) hF_int hF'_meas h_bound hbound_int
    (Filter.Eventually.of_forall fun y x _ => hdiff_pt y x)
  refine hderiv_int.congr_fderiv (Eq.symm ?_)
  ext v
  have hint_F' : Integrable (F' z) volume :=
    hbound_int.mono' hF'_meas (h_bound.mono fun y hy => hy z (Metric.mem_closedBall_self zero_le_one))
  rw [ContinuousLinearMap.integral_apply hint_F', innerSL_apply_apply]
  have hback : ∫ y, F' z y v ∂volume = ∫ w, inner ℝ (φ (z + w) • w) v ∂(stdGauss d) := by
    rw [integral_stdGauss_eq_volume]
    have htr := integral_add_left_eq_self (fun y => F' z y v) z (μ := volume)
    rw [← htr]
    congr 1; ext w
    simp only [F', add_sub_cancel_left, smul_apply, innerSL_apply_apply, smul_eq_mul,
      real_inner_smul_left]
    ring
  rw [hback]
  exact (((innerSL ℝ).flip v).integral_comp_comm
    (integrable_hasPolyGrowth_smul_id ⟨hmeas, C, k, hC, hbd⟩ z)).symm

/-- Helper: pull `inner ℝ · v` through a Bochner integral. -/
private lemma inner_integral_left_eq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f : Ω → EuclideanSpace ℝ (Fin d)} (hf : Integrable f μ) (v : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (∫ ω, f ω ∂μ) v = ∫ ω, inner ℝ (f ω) v ∂μ :=
  (((innerSL ℝ).flip v).integral_comp_comm hf).symm

/-- Exact 2nd Fréchet derivative: `z ↦ ⟨gaussGrad φ z, u⟩` has derivative `v ↦ gaussHessBilin φ z u v`. -/
theorem hasFDerivAt_gaussGrad_inner {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (z u : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun x => inner ℝ (gaussGrad φ x) u)
      (innerSL ℝ (∫ w, (φ (z + w) * inner ℝ u w) • w ∂(stdGauss d)) -
        gaussSmooth φ z • innerSL ℝ u) z := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
  have hcov : ∀ x : EuclideanSpace ℝ (Fin d),
      inner ℝ (gaussGrad φ x) u =
        ∫ y, φ y * inner ℝ u (y - x) * stdGaussDensity d (y - x) ∂volume := by
    intro x
    unfold gaussGrad
    rw [inner_integral_left_eq (integrable_hasPolyGrowth_smul_id ⟨hmeas, C, k, hC, hbd⟩ x) u,
      integral_stdGauss_eq_volume]
    have htr := integral_add_left_eq_self
      (fun y => φ y * inner ℝ u (y - x) * stdGaussDensity d (y - x)) x (μ := volume)
    rw [← htr]
    congr 1; ext w
    simp only [real_inner_smul_left, smul_eq_mul, add_sub_cancel_left, real_inner_comm w u]
    ring
  rw [show (fun x => inner ℝ (gaussGrad φ x) u) =
      fun x => ∫ y, φ y * inner ℝ u (y - x) * stdGaussDensity d (y - x) ∂volume from funext hcov]
  let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ :=
    fun x y => φ y * inner ℝ u (y - x) * stdGaussDensity d (y - x)
  let F' : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ :=
    fun x y =>
      (φ y * stdGaussDensity d (y - x)) •
        (inner ℝ u (y - x) • innerSL ℝ (y - x) - innerSL ℝ u)
  have hdiff_pt : ∀ y x, HasFDerivAt (fun x' => F x' y) (F' x y) x := fun y x => by
    have h1 : HasFDerivAt (fun x' => inner ℝ u (y - x')) (-innerSL ℝ u) x := by
      have hsub : HasFDerivAt (fun x' : EuclideanSpace ℝ (Fin d) => y - x')
          (-ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x := by
        exact ((hasFDerivAt_const y x).sub (hasFDerivAt_id x)).congr_fderiv (by ext v; simp)
      have hc := (innerSL ℝ u).hasFDerivAt.comp x hsub
      exact hc.congr_fderiv (by ext v; simp [neg_apply, innerSL_apply_apply])
    have h2 := hasFDerivAt_stdGaussDensity_sub y x
    have hprod := (h1.mul h2).const_mul (φ y)
    have hfun : (fun y_1 => φ y * ((fun x' => inner ℝ u (y - x')) *
        fun z' => stdGaussDensity d (y - z')) y_1) = fun x' => F x' y := by
      ext x'; dsimp [F, Pi.mul_apply]; ring
    rw [hfun] at hprod
    exact hprod.congr_fderiv (by
      ext v
      simp only [F', smul_apply, sub_apply, add_apply, neg_apply, innerSL_apply_apply,
        smul_eq_mul]
      ring)
  have hF_meas : ∀ x, AEStronglyMeasurable (F x) volume := fun x =>
    ((hmeas.mul ((innerSL ℝ u).continuous.measurable.comp (measurable_id.sub measurable_const))).mul
      ((continuous_stdGaussDensity d).measurable.comp (measurable_id.sub measurable_const))).aestronglyMeasurable
  have hF'_meas : AEStronglyMeasurable (F' z) volume := by
    have h1 : Measurable (fun y => φ y * stdGaussDensity d (y - z)) :=
      hmeas.mul ((continuous_stdGaussDensity d).measurable.comp (measurable_id.sub measurable_const))
    have h2 : Continuous (fun y : EuclideanSpace ℝ (Fin d) =>
        inner ℝ u (y - z) • innerSL ℝ (y - z) - innerSL ℝ u) :=
      (((innerSL ℝ u).continuous.comp (continuous_id.sub continuous_const)).smul
        ((innerSL ℝ).continuous.comp (continuous_id.sub continuous_const))).sub continuous_const
    exact (h1.smul h2.measurable).aestronglyMeasurable
  let Cbd : ℝ := C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) *
    (‖u‖ * ((1 + ‖z‖ + 1) ^ 2 + 1))
  let bound : EuclideanSpace ℝ (Fin d) → ℝ :=
    fun y => Cbd * ((1 + ‖y‖) ^ (k + 2) * Real.exp (-‖y - z‖ ^ 2 / 4))
  have hbound_int : Integrable bound volume :=
    (integrable_poly_exp_quarter_volume d (k + 2) z).const_mul Cbd
  have hF_int : Integrable (F z) volume := by
    refine Integrable.mono' ((integrable_poly_exp_quarter_volume d (k + 1) z).const_mul
        (C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * (‖u‖ * (1 + ‖z‖ + 1))))
      (hF_meas z) ?_
    filter_upwards with y
    have hyz : ‖y - z‖ ≤ (1 + ‖z‖ + 1) * (1 + ‖y‖) := by
      have := norm_sub_le y z; nlinarith [norm_nonneg y, norm_nonneg z]
    have hdens := exp_neg_half_norm_sub_le z z y (by simp)
    have hdens2 : stdGaussDensity d (y - z) ≤
        (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by
      unfold stdGaussDensity
      have hpi : 0 < (2 * Real.pi) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
      calc (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (-‖y - z‖ ^ 2 / 2)
          ≤ (2 * Real.pi) ^ (-(d : ℝ) / 2) * (Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hdens hpi.le
        _ = (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by ring
    dsimp [F]
    rw [abs_mul, abs_mul, abs_of_pos (stdGaussDensity_pos d _)]
    have h1 := mul_le_mul (hbd y) (le_trans (abs_real_inner_le_norm u (y - z))
      (mul_le_mul_of_nonneg_left hyz (norm_nonneg u))) (abs_nonneg _) (by positivity)
    have h2 := mul_le_mul h1 hdens2 (stdGaussDensity_nonneg d _) (by positivity)
    calc |φ y| * |inner ℝ u (y - z)| * stdGaussDensity d (y - z)
        ≤ C * (1 + ‖y‖) ^ k * (‖u‖ * ((1 + ‖z‖ + 1) * (1 + ‖y‖))) *
            ((2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) := h2
      _ = C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * (‖u‖ * (1 + ‖z‖ + 1)) *
            ((1 + ‖y‖) ^ (k + 1) * Real.exp (-‖y - z‖ ^ 2 / 4)) := by rw [pow_succ]; ring
  have h_bound : ∀ᵐ y ∂volume, ∀ x ∈ Metric.closedBall z 1, ‖F' x y‖ ≤ bound y := by
    filter_upwards with y x hx
    have hxz : ‖x - z‖ ≤ 1 := by simpa [Metric.mem_closedBall, dist_eq_norm] using hx
    have hyx : ‖y - x‖ ≤ (1 + ‖z‖ + 1) * (1 + ‖y‖) := by
      have h1 : ‖x‖ ≤ ‖z‖ + 1 := by
        have hx_eq : x = (x - z) + z := by abel
        calc ‖x‖ = ‖(x - z) + z‖ := congrArg norm hx_eq
          _ ≤ ‖x - z‖ + ‖z‖ := norm_add_le _ _
          _ ≤ ‖z‖ + 1 := by linarith
      have h2 : ‖y - x‖ ≤ ‖y‖ + ‖x‖ := norm_sub_le y x
      nlinarith [norm_nonneg y, norm_nonneg z]
    have hlin : ‖inner ℝ u (y - x) • innerSL ℝ (y - x) - innerSL ℝ u‖ ≤
        ‖u‖ * ((1 + ‖z‖ + 1) ^ 2 + 1) * (1 + ‖y‖) ^ 2 := by
      have h1 : ‖innerSL ℝ (y - x)‖ ≤ ‖y - x‖ :=
        ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun v => by
          rw [innerSL_apply_apply, Real.norm_eq_abs]; exact abs_real_inner_le_norm (y - x) v
      have h2 : ‖innerSL ℝ u‖ ≤ ‖u‖ :=
        ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun v => by
          rw [innerSL_apply_apply, Real.norm_eq_abs]; exact abs_real_inner_le_norm u v
      have h3 : ‖inner ℝ u (y - x) • innerSL ℝ (y - x) - innerSL ℝ u‖ ≤
          |inner ℝ u (y - x)| * ‖innerSL ℝ (y - x)‖ + ‖innerSL ℝ u‖ := by
        calc ‖inner ℝ u (y - x) • innerSL ℝ (y - x) - innerSL ℝ u‖
            ≤ ‖inner ℝ u (y - x) • innerSL ℝ (y - x)‖ + ‖innerSL ℝ u‖ := norm_sub_le _ _
          _ = |inner ℝ u (y - x)| * ‖innerSL ℝ (y - x)‖ + ‖innerSL ℝ u‖ := by
              rw [norm_smul, Real.norm_eq_abs]
      have h4 : |inner ℝ u (y - x)| * ‖innerSL ℝ (y - x)‖ ≤ ‖u‖ * ‖y - x‖ ^ 2 := by
        have ha := abs_real_inner_le_norm u (y - x)
        calc |inner ℝ u (y - x)| * ‖innerSL ℝ (y - x)‖
            ≤ (‖u‖ * ‖y - x‖) * ‖y - x‖ := mul_le_mul ha h1 (norm_nonneg _) (by positivity)
          _ = ‖u‖ * ‖y - x‖ ^ 2 := by ring
      have h5 : ‖y - x‖ ^ 2 ≤ (1 + ‖z‖ + 1) ^ 2 * (1 + ‖y‖) ^ 2 := by
        rw [← mul_pow]; exact pow_le_pow_left₀ (norm_nonneg _) hyx 2
      have h1le : (1 : ℝ) ≤ (1 + ‖y‖) ^ 2 := one_le_pow₀ (by linarith [norm_nonneg y])
      nlinarith [norm_nonneg u]
    have hdens := exp_neg_half_norm_sub_le z x y hxz
    have hdens2 : stdGaussDensity d (y - x) ≤
        (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by
      unfold stdGaussDensity
      have hpi : 0 < (2 * Real.pi) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
      calc (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (-‖y - x‖ ^ 2 / 2)
          ≤ (2 * Real.pi) ^ (-(d : ℝ) / 2) * (Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hdens hpi.le
        _ = (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4) := by ring
    dsimp [F', bound, Cbd]
    rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_pos (stdGaussDensity_pos d _)]
    have h1 := mul_le_mul (hbd y) hdens2 (stdGaussDensity_nonneg d _) (by positivity)
    have h2 := mul_le_mul h1 hlin (norm_nonneg _) (by positivity)
    calc |φ y| * stdGaussDensity d (y - x) * ‖inner ℝ u (y - x) • innerSL ℝ (y - x) - innerSL ℝ u‖
        ≤ C * (1 + ‖y‖) ^ k *
            ((2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) *
            (‖u‖ * ((1 + ‖z‖ + 1) ^ 2 + 1) * (1 + ‖y‖) ^ 2) := h2
      _ = C * (2 * Real.pi) ^ (-(d : ℝ) / 2) * Real.exp (1 / 2) *
            (‖u‖ * ((1 + ‖z‖ + 1) ^ 2 + 1)) *
            ((1 + ‖y‖) ^ (k + 2) * Real.exp (-‖y - z‖ ^ 2 / 4)) := by rw [pow_add]; ring
  have hderiv_int := hasFDerivAt_integral_of_dominated_of_fderiv_le
    (s := Metric.closedBall z 1) (Metric.closedBall_mem_nhds z zero_lt_one)
    (Filter.Eventually.of_forall hF_meas) hF_int hF'_meas h_bound hbound_int
    (Filter.Eventually.of_forall fun y x _ => hdiff_pt y x)
  refine hderiv_int.congr_fderiv (Eq.symm ?_)
  ext v
  have hint_F' : Integrable (F' z) volume :=
    hbound_int.mono' hF'_meas (h_bound.mono fun y hy => hy z (Metric.mem_closedBall_self zero_le_one))
  rw [ContinuousLinearMap.integral_apply hint_F', sub_apply, smul_apply, innerSL_apply_apply,
    innerSL_apply_apply, smul_eq_mul]
  have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (φ (z + w) * inner ℝ u w) • w) (stdGauss d) := by
    have hmeas_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) => (φ (z + w) * inner ℝ u w) • w) :=
      ((hmeas.comp (continuous_const.add continuous_id).measurable).mul
        (innerSL ℝ u).continuous.measurable).smul measurable_id
    refine Integrable.mono' ((integrable_pow_one_add_norm d (k + 2)).const_mul (C * (1 + ‖z‖) ^ k * ‖u‖))
      hmeas_w.aestronglyMeasurable ?_
    filter_upwards with w
    rw [norm_smul, Real.norm_eq_abs, abs_mul]
    have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
      have := norm_add_le z w; nlinarith [norm_nonneg z, norm_nonneg w]
    have h1 : |φ (z + w)| ≤ C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by
      calc |φ (z + w)| ≤ C * (1 + ‖z + w‖) ^ k := hbd (z + w)
        _ ≤ C * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
        _ = C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
    have h2 : |inner ℝ u w| * ‖w‖ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by
      have := abs_real_inner_le_norm u w
      calc |inner ℝ u w| * ‖w‖ ≤ (‖u‖ * ‖w‖) * ‖w‖ := mul_le_mul_of_nonneg_right this (norm_nonneg w)
        _ = ‖u‖ * ‖w‖ ^ 2 := by ring
        _ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := mul_le_mul_of_nonneg_left (by nlinarith [norm_nonneg w]) (norm_nonneg u)
    calc |φ (z + w)| * |inner ℝ u w| * ‖w‖
        = |φ (z + w)| * (|inner ℝ u w| * ‖w‖) := by ring
      _ ≤ (C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k) * (‖u‖ * (1 + ‖w‖) ^ 2) :=
          mul_le_mul h1 h2 (by positivity) (by positivity)
      _ = C * (1 + ‖z‖) ^ k * ‖u‖ * (1 + ‖w‖) ^ (k + 2) := by rw [pow_add]; ring
  rw [inner_integral_left_eq hint_w v]
  have hint_s : Integrable (fun w => φ (z + w) * inner ℝ u v) (stdGauss d) :=
    (integrable_hasPolyGrowth_shift ⟨hmeas, C, k, hC, hbd⟩ z).mul_const _
  have hint_t : Integrable (fun w => inner ℝ ((φ (z + w) * inner ℝ u w) • w) v) (stdGauss d) :=
    ((innerSL ℝ).flip v).integrable_comp hint_w
  rw [show gaussSmooth φ z * inner ℝ u v = ∫ w, φ (z + w) * inner ℝ u v ∂(stdGauss d) from by
    unfold gaussSmooth; rw [integral_mul_const]]
  rw [← integral_sub hint_t hint_s, integral_stdGauss_eq_volume]
  have htr := integral_add_left_eq_self (fun y => F' z y v) z (μ := volume)
  rw [← htr]
  congr 1; ext w
  simp only [F', add_sub_cancel_left, smul_apply, sub_apply,
    innerSL_apply_apply, real_inner_smul_left, smul_eq_mul]
  ring

lemma hasDerivAt_gaussSmooth_line {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (z u : EuclideanSpace ℝ (Fin d)) (t : ℝ) :
    HasDerivAt (fun s : ℝ => gaussSmooth φ (z + s • u))
      (inner ℝ (gaussGrad φ (z + t • u)) u) t := by
  have hline : HasDerivAt (fun s : ℝ => z + s • u) u t := by
    simpa using ((hasDerivAt_id t).smul_const u).const_add z
  have h := (hasFDerivAt_gaussSmooth hφ (z + t • u)).comp_hasDerivAt t hline
  rw [innerSL_apply_apply] at h
  exact h

lemma hasDerivAt_gaussGrad_line {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (z u : EuclideanSpace ℝ (Fin d)) (t : ℝ) :
    HasDerivAt (fun s : ℝ => inner ℝ (gaussGrad φ (z + s • u)) u)
      (gaussHessBilin φ (z + t • u) u u) t := by
  have hline : HasDerivAt (fun s : ℝ => z + s • u) u t := by
    simpa using ((hasDerivAt_id t).smul_const u).const_add z
  have h := (hasFDerivAt_gaussGrad_inner hφ (z + t • u) u).comp_hasDerivAt t hline
  have heq : (innerSL ℝ (∫ w, (φ (z + t • u + w) * inner ℝ u w) • w ∂(stdGauss d)) -
      gaussSmooth φ (z + t • u) • innerSL ℝ u) u = gaussHessBilin φ (z + t • u) u u := by
    obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
    have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (φ (z + t • u + w) * inner ℝ u w) • w) (stdGauss d) := by
      have hmeas_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
          (φ (z + t • u + w) * inner ℝ u w) • w) :=
        ((hmeas.comp (continuous_const.add continuous_id).measurable).mul
          (innerSL ℝ u).continuous.measurable).smul measurable_id
      refine Integrable.mono'
        ((integrable_pow_one_add_norm d (k + 2)).const_mul (C * (1 + ‖z + t • u‖) ^ k * ‖u‖))
        hmeas_w.aestronglyMeasurable ?_
      filter_upwards with w
      rw [norm_smul, Real.norm_eq_abs, abs_mul]
      have htri : 1 + ‖z + t • u + w‖ ≤ (1 + ‖z + t • u‖) * (1 + ‖w‖) := by
        have := norm_add_le (z + t • u) w; nlinarith [norm_nonneg (z + t • u), norm_nonneg w]
      have h1 : |φ (z + t • u + w)| ≤ C * (1 + ‖z + t • u‖) ^ k * (1 + ‖w‖) ^ k := by
        calc |φ (z + t • u + w)| ≤ C * (1 + ‖z + t • u + w‖) ^ k := hbd _
          _ ≤ C * ((1 + ‖z + t • u‖) * (1 + ‖w‖)) ^ k :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
          _ = C * (1 + ‖z + t • u‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
      have h2 : |inner ℝ u w| * ‖w‖ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by
        have := abs_real_inner_le_norm u w
        calc |inner ℝ u w| * ‖w‖ ≤ (‖u‖ * ‖w‖) * ‖w‖ := mul_le_mul_of_nonneg_right this (norm_nonneg w)
          _ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by nlinarith [norm_nonneg u, norm_nonneg w]
      calc |φ (z + t • u + w)| * |inner ℝ u w| * ‖w‖
          = |φ (z + t • u + w)| * (|inner ℝ u w| * ‖w‖) := by ring
        _ ≤ (C * (1 + ‖z + t • u‖) ^ k * (1 + ‖w‖) ^ k) * (‖u‖ * (1 + ‖w‖) ^ 2) :=
            mul_le_mul h1 h2 (by positivity) (by positivity)
        _ = C * (1 + ‖z + t • u‖) ^ k * ‖u‖ * (1 + ‖w‖) ^ (k + 2) := by rw [pow_add]; ring
    rw [sub_apply, smul_apply, innerSL_apply_apply, innerSL_apply_apply, smul_eq_mul,
      inner_integral_left_eq hint_w u]
    have hint_t : Integrable (fun w => inner ℝ ((φ (z + t • u + w) * inner ℝ u w) • w) u) (stdGauss d) :=
      ((innerSL ℝ).flip u).integrable_comp hint_w
    have hint_s := (integrable_hasPolyGrowth_shift ⟨hmeas, C, k, hC, hbd⟩ (z + t • u)).mul_const (inner ℝ u u)
    rw [show gaussSmooth φ (z + t • u) * inner ℝ u u =
        ∫ w, φ (z + t • u + w) * inner ℝ u u ∂(stdGauss d) from by
      unfold gaussSmooth; rw [integral_mul_const],
      ← integral_sub hint_t hint_s]
    unfold gaussHessBilin
    congr 1; ext w
    simp only [real_inner_smul_left, real_inner_comm w u]
    ring
  rw [heq] at h
  exact h

lemma gaussSmooth_convexOn {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (hconv : ConvexOn ℝ Set.univ φ) : ConvexOn ℝ Set.univ (gaussSmooth φ) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  unfold gaussSmooth
  rw [← integral_const_mul, ← integral_const_mul,
    ← integral_add ((integrable_hasPolyGrowth_shift hφ x).const_mul a)
      ((integrable_hasPolyGrowth_shift hφ y).const_mul b)]
  refine integral_mono (integrable_hasPolyGrowth_shift hφ (a • x + b • y))
    (((integrable_hasPolyGrowth_shift hφ x).const_mul a).add
      ((integrable_hasPolyGrowth_shift hφ y).const_mul b)) fun w => ?_
  have hcomb : a • x + b • y + w = a • (x + w) + b • (y + w) := by
    rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hab, one_smul]
  rw [hcomb]
  simpa [smul_eq_mul] using hconv.2 (Set.mem_univ (x + w)) (Set.mem_univ (y + w)) ha hb hab

/-- Convexity implies positive semidefinite Gaussian-smoothed Hessian (`M ⪰ 0`). -/
lemma gaussHessBilin_nonneg_of_convex {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ : HasPolyGrowth φ)
    (hconv : ConvexOn ℝ Set.univ φ) (z u : EuclideanSpace ℝ (Fin d)) :
    0 ≤ gaussHessBilin φ z u u := by
  let g : ℝ → ℝ := fun s => gaussSmooth φ (z + s • u)
  let g' : ℝ → ℝ := fun s => inner ℝ (gaussGrad φ (z + s • u)) u
  have hg_conv : ConvexOn ℝ Set.univ g := by
    refine ⟨convex_univ, fun s _ t _ a b ha hb hab => ?_⟩
    have hpt : z + (a * s + b * t) • u = a • (z + s • u) + b • (z + t • u) := by
      rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hab, one_smul, add_smul, smul_smul, smul_smul]
    have h1 := (gaussSmooth_convexOn hφ hconv).2 (Set.mem_univ (z + s • u)) (Set.mem_univ (z + t • u)) ha hb hab
    simp only [g, smul_eq_mul] at h1 ⊢
    rw [hpt]
    exact h1
  have hg'_mono : Monotone g' := by
    intro s t hst
    by_cases heq : s = t
    · rw [heq]
    · have hlt : s < t := lt_of_le_of_ne hst heq
      have hderiv_s : HasDerivAt g (g' s) s := hasDerivAt_gaussSmooth_line hφ z u s
      have hderiv_t : HasDerivAt g (g' t) t := hasDerivAt_gaussSmooth_line hφ z u t
      have h1 : g' s ≤ (g t - g s) / (t - s) := by
        have hslope := hderiv_s.tendsto_slope_zero_right
        refine le_of_tendsto hslope ?_
        filter_upwards [Ioc_mem_nhdsGT (sub_pos.mpr hlt)] with h hh
        have hcomb : s + h = (1 - h / (t - s)) * s + (h / (t - s)) * t := by
          field_simp [(sub_pos.mpr hlt).ne']; ring
        have h01 : 0 ≤ h / (t - s) := div_nonneg hh.1.le (sub_pos.mpr hlt).le
        have h10 : 0 ≤ 1 - h / (t - s) := by
          have : h / (t - s) ≤ 1 := (div_le_one (sub_pos.mpr hlt)).mpr hh.2
          linarith
        have hc := hg_conv.2 (Set.mem_univ s) (Set.mem_univ t) h10 h01 (by ring)
        simp only [smul_eq_mul] at hc
        rw [← hcomb] at hc
        simp only [smul_eq_mul, inv_mul_eq_div]
        rw [div_le_div_iff₀ hh.1 (sub_pos.mpr hlt)]
        have hc2 := mul_le_mul_of_nonneg_right hc (sub_pos.mpr hlt).le
        have hne : t - s ≠ 0 := (sub_pos.mpr hlt).ne'
        have hrew : ((1 - h / (t - s)) * g s + h / (t - s) * g t) * (t - s) =
            (t - s) * g s + h * (g t - g s) := by field_simp [hne]; ring
        linarith
      have h2 : (g t - g s) / (t - s) ≤ g' t := by
        have hslope := hderiv_t.tendsto_slope_zero_left
        refine ge_of_tendsto hslope ?_
        filter_upwards [Ico_mem_nhdsLT (neg_lt_zero.mpr (sub_pos.mpr hlt))] with h hh
        have hneg : 0 < -h := neg_pos.mpr hh.2
        have hle_ts : -h ≤ t - s := by linarith [hh.1]
        have hcomb : t + h = ((-h) / (t - s)) * s + (1 - (-h) / (t - s)) * t := by
          field_simp [(sub_pos.mpr hlt).ne']; ring
        have h01 : 0 ≤ (-h) / (t - s) := div_nonneg hneg.le (sub_pos.mpr hlt).le
        have h10 : 0 ≤ 1 - (-h) / (t - s) := by
          have : (-h) / (t - s) ≤ 1 := (div_le_one (sub_pos.mpr hlt)).mpr hle_ts
          linarith
        have hc := hg_conv.2 (Set.mem_univ s) (Set.mem_univ t) h01 h10 (by ring)
        simp only [smul_eq_mul] at hc
        rw [← hcomb] at hc
        simp only [smul_eq_mul, inv_mul_eq_div]
        have hrew_slope : (g (t + h) - g t) / h = (g t - g (t + h)) / (-h) := by
          rw [← neg_div_neg_eq]; ring_nf
        rw [hrew_slope, div_le_div_iff₀ (sub_pos.mpr hlt) hneg]
        have hc2 := mul_le_mul_of_nonneg_right hc (sub_pos.mpr hlt).le
        have hne : t - s ≠ 0 := (sub_pos.mpr hlt).ne'
        have hrew : (-h / (t - s) * g s + (1 - -h / (t - s)) * g t) * (t - s) =
            (t - s) * g t - (-h) * (g t - g s) := by field_simp [hne]; ring
        linarith
      exact le_trans h1 h2
  have hd0 : HasDerivAt g' (gaussHessBilin φ z u u) 0 := by
    simpa using hasDerivAt_gaussGrad_line hφ z u 0
  have hslope := hd0.tendsto_slope_zero_right
  refine ge_of_tendsto hslope ?_
  filter_upwards [self_mem_nhdsWithin] with h hh
  simp only [zero_add, smul_eq_mul, inv_mul_eq_div]
  exact div_nonneg (sub_nonneg.mpr (hg'_mono hh.le)) hh.le

/-- Gaussian integration by parts in direction `u` for a `C¹` function `φ` with polynomial-growth
gradient `g`: `⟨gaussGrad φ z, u⟩ = E[⟨g(z + W), u⟩]`. -/
lemma gaussGrad_inner_eq_integral_fderiv {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    {g : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hφ : HasPolyGrowth φ) (hg_cont : Continuous g)
    (hg_poly : HasPolyGrowth (fun x => ‖g x‖))
    (hdiff : ∀ x, HasFDerivAt φ (innerSL ℝ (g x)) x)
    (z u : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (gaussGrad φ z) u = ∫ w, inner ℝ (g (z + w)) u ∂(stdGauss d) := by
  have hd_left : HasDerivAt (fun s : ℝ => gaussSmooth φ (z + s • u))
      (inner ℝ (gaussGrad φ z) u) 0 := by
    simpa using hasDerivAt_gaussSmooth_line hφ z u 0
  have hd_right : HasDerivAt (fun s : ℝ => gaussSmooth φ (z + s • u))
      (∫ w, inner ℝ (g (z + w)) u ∂(stdGauss d)) 0 := by
    obtain ⟨_, Cg, kg, hCg, hbdg⟩ := hg_poly
    let F : ℝ → EuclideanSpace ℝ (Fin d) → ℝ := fun s w => φ (z + s • u + w)
    let F' : ℝ → EuclideanSpace ℝ (Fin d) → ℝ := fun s w => inner ℝ (g (z + s • u + w)) u
    have hF_meas : ∀ s, AEStronglyMeasurable (F s) (stdGauss d) := fun s =>
      (hφ.1.comp ((continuous_const.add continuous_id).measurable)).aestronglyMeasurable
    have hF_int : Integrable (F 0) (stdGauss d) := by
      simpa [F] using integrable_hasPolyGrowth_shift hφ z
    have hF'_meas : AEStronglyMeasurable (F' 0) (stdGauss d) := by
      have hc : Continuous (F' 0) :=
        ((innerSL ℝ).flip u).continuous.comp (hg_cont.comp (continuous_const.add continuous_id))
      exact hc.aestronglyMeasurable
    let bound : EuclideanSpace ℝ (Fin d) → ℝ :=
      fun w => Cg * (1 + ‖z‖ + ‖u‖) ^ kg * ‖u‖ * (1 + ‖w‖) ^ kg
    have hbound_int : Integrable bound (stdGauss d) :=
      (integrable_pow_one_add_norm d kg).const_mul _
    have h_bound : ∀ᵐ w ∂(stdGauss d), ∀ s ∈ Metric.closedBall (0 : ℝ) 1, ‖F' s w‖ ≤ bound w := by
      filter_upwards with w s hs
      have hs1 : |s| ≤ 1 := by simpa [Metric.mem_closedBall, Real.dist_eq] using hs
      dsimp [F', bound]
      have htri : 1 + ‖z + s • u + w‖ ≤ (1 + ‖z‖ + ‖u‖) * (1 + ‖w‖) := by
        have h1 : ‖z + s • u‖ ≤ ‖z‖ + ‖u‖ := by
          calc ‖z + s • u‖ ≤ ‖z‖ + ‖s • u‖ := norm_add_le _ _
            _ = ‖z‖ + |s| * ‖u‖ := by rw [norm_smul, Real.norm_eq_abs]
            _ ≤ ‖z‖ + 1 * ‖u‖ := by nlinarith [norm_nonneg u]
            _ = ‖z‖ + ‖u‖ := by ring
        have h2 := norm_add_le (z + s • u) w
        nlinarith [norm_nonneg z, norm_nonneg u, norm_nonneg w]
      have hgn : ‖g (z + s • u + w)‖ ≤ Cg * (1 + ‖z‖ + ‖u‖) ^ kg * (1 + ‖w‖) ^ kg := by
        have h0 := hbdg (z + s • u + w)
        rw [abs_of_nonneg (norm_nonneg _)] at h0
        calc ‖g (z + s • u + w)‖ ≤ Cg * (1 + ‖z + s • u + w‖) ^ kg := h0
          _ ≤ Cg * ((1 + ‖z‖ + ‖u‖) * (1 + ‖w‖)) ^ kg :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri kg) hCg
          _ = Cg * (1 + ‖z‖ + ‖u‖) ^ kg * (1 + ‖w‖) ^ kg := by rw [mul_pow]; ring
      calc |inner ℝ (g (z + s • u + w)) u|
          ≤ ‖g (z + s • u + w)‖ * ‖u‖ := abs_real_inner_le_norm _ _
        _ ≤ Cg * (1 + ‖z‖ + ‖u‖) ^ kg * (1 + ‖w‖) ^ kg * ‖u‖ :=
            mul_le_mul_of_nonneg_right hgn (norm_nonneg u)
        _ = Cg * (1 + ‖z‖ + ‖u‖) ^ kg * ‖u‖ * (1 + ‖w‖) ^ kg := by ring
    have hdiff_pt : ∀ w s, HasDerivAt (fun s' => F s' w) (F' s w) s := fun w s => by
      have hline : HasDerivAt (fun s' : ℝ => z + s' • u + w) u s := by
        simpa using (((hasDerivAt_id s).smul_const u).const_add z).add_const w
      have hc := (hdiff (z + s • u + w)).comp_hasDerivAt s hline
      rw [innerSL_apply_apply] at hc
      exact hc
    have hres := hasDerivAt_integral_of_dominated_loc_of_deriv_le
      (s := Metric.closedBall (0 : ℝ) 1) (Metric.closedBall_mem_nhds 0 zero_lt_one)
      (Filter.Eventually.of_forall hF_meas) hF_int hF'_meas h_bound hbound_int
      (Filter.Eventually.of_forall fun w s _ => hdiff_pt w s)
    simpa [gaussSmooth, F, F'] using hres.2
  exact hd_left.unique hd_right

/-- Gaussian integration by parts for the Hessian of a `C¹` function:
`gaussHessBilin φ z u v = E[⟨g(z + W), u⟩ ⟨v, W⟩]`. -/
lemma gaussHessBilin_eq_integral_fderiv {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    {g : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hφ : HasPolyGrowth φ) (hg_cont : Continuous g)
    (hg_poly : HasPolyGrowth (fun x => ‖g x‖))
    (hdiff : ∀ x, HasFDerivAt φ (innerSL ℝ (g x)) x)
    (z u v : EuclideanSpace ℝ (Fin d)) :
    gaussHessBilin φ z u v = ∫ w, inner ℝ (g (z + w)) u * inner ℝ v w ∂(stdGauss d) := by
  let ψ : EuclideanSpace ℝ (Fin d) → ℝ := fun x => inner ℝ (g x) u
  have hψ_poly : HasPolyGrowth ψ := by
    obtain ⟨_, Cg, kg, hCg, hbdg⟩ := hg_poly
    have hψ_meas : Measurable ψ := (((innerSL ℝ).flip u).continuous.comp hg_cont).measurable
    refine ⟨hψ_meas, Cg * ‖u‖, kg, by positivity, fun x => ?_⟩
    have h0 := hbdg x; rw [abs_of_nonneg (norm_nonneg _)] at h0
    calc |inner ℝ (g x) u| ≤ ‖g x‖ * ‖u‖ := abs_real_inner_le_norm _ _
      _ ≤ Cg * (1 + ‖x‖) ^ kg * ‖u‖ := mul_le_mul_of_nonneg_right h0 (norm_nonneg u)
      _ = Cg * ‖u‖ * (1 + ‖x‖) ^ kg := by ring
  have hfun_eq : (fun x => inner ℝ (gaussGrad φ x) u) = gaussSmooth ψ :=
    funext fun x => gaussGrad_inner_eq_integral_fderiv hφ hg_cont hg_poly hdiff x u
  have hd1 := hasFDerivAt_gaussGrad_inner hφ z u
  rw [hfun_eq] at hd1
  have hd2 := hasFDerivAt_gaussSmooth hψ_poly z
  have hfeq := congrArg (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ => L v) (hd1.unique hd2)
  have hrhs : innerSL ℝ (gaussGrad ψ z) v = ∫ w, inner ℝ (g (z + w)) u * inner ℝ v w ∂(stdGauss d) := by
    rw [innerSL_apply_apply]
    unfold gaussGrad
    rw [inner_integral_left_eq (integrable_hasPolyGrowth_smul_id hψ_poly z) v]
    congr 1; ext w
    simp [ψ, real_inner_smul_left, real_inner_comm w v]
  have hlhs : (innerSL ℝ (∫ w, (φ (z + w) * inner ℝ u w) • w ∂(stdGauss d)) -
      gaussSmooth φ z • innerSL ℝ u) v = gaussHessBilin φ z u v := by
    obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
    have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (φ (z + w) * inner ℝ u w) • w) (stdGauss d) := by
      have hmeas_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
          (φ (z + w) * inner ℝ u w) • w) :=
        ((hmeas.comp (continuous_const.add continuous_id).measurable).mul
          (innerSL ℝ u).continuous.measurable).smul measurable_id
      refine Integrable.mono'
        ((integrable_pow_one_add_norm d (k + 2)).const_mul (C * (1 + ‖z‖) ^ k * ‖u‖))
        hmeas_w.aestronglyMeasurable ?_
      filter_upwards with w
      rw [norm_smul, Real.norm_eq_abs, abs_mul]
      have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
        have := norm_add_le z w; nlinarith [norm_nonneg z, norm_nonneg w]
      have h1 : |φ (z + w)| ≤ C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by
        calc |φ (z + w)| ≤ C * (1 + ‖z + w‖) ^ k := hbd _
          _ ≤ C * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
          _ = C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
      have h2 : |inner ℝ u w| * ‖w‖ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by
        have := abs_real_inner_le_norm u w
        calc |inner ℝ u w| * ‖w‖ ≤ (‖u‖ * ‖w‖) * ‖w‖ := mul_le_mul_of_nonneg_right this (norm_nonneg w)
          _ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by nlinarith [norm_nonneg u, norm_nonneg w]
      calc |φ (z + w)| * |inner ℝ u w| * ‖w‖
          = |φ (z + w)| * (|inner ℝ u w| * ‖w‖) := by ring
        _ ≤ (C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k) * (‖u‖ * (1 + ‖w‖) ^ 2) :=
            mul_le_mul h1 h2 (by positivity) (by positivity)
        _ = C * (1 + ‖z‖) ^ k * ‖u‖ * (1 + ‖w‖) ^ (k + 2) := by rw [pow_add]; ring
    rw [sub_apply, smul_apply, innerSL_apply_apply, innerSL_apply_apply, smul_eq_mul,
      inner_integral_left_eq hint_w v]
    have hint_t : Integrable (fun w => inner ℝ ((φ (z + w) * inner ℝ u w) • w) v) (stdGauss d) :=
      ((innerSL ℝ).flip v).integrable_comp hint_w
    have hint_s := (integrable_hasPolyGrowth_shift ⟨hmeas, C, k, hC, hbd⟩ z).mul_const (inner ℝ u v)
    rw [show gaussSmooth φ z * inner ℝ u v =
        ∫ w, φ (z + w) * inner ℝ u v ∂(stdGauss d) from by
      unfold gaussSmooth; rw [integral_mul_const],
      ← integral_sub hint_t hint_s]
    unfold gaussHessBilin
    congr 1; ext w
    simp only [real_inner_smul_left, real_inner_comm w v]
    ring
  rw [← hlhs, hfeq, hrhs]

/-- Nonsmooth Lipschitz gradient bound: if `φ` is `K`-Lipschitz, `‖gaussGrad φ z‖ ≤ K`. -/
lemma norm_gaussGrad_le_of_lipschitz {φ : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖) (z : EuclideanSpace ℝ (Fin d)) :
    ‖gaussGrad φ z‖ ≤ K := by
  have hφ := hasPolyGrowth_of_lipschitz hK hlip
  have hG_lip : ∀ x y, |gaussSmooth φ x - gaussSmooth φ y| ≤ K * ‖x - y‖ := by
    intro x y
    unfold gaussSmooth
    rw [← integral_sub (integrable_hasPolyGrowth_shift hφ x) (integrable_hasPolyGrowth_shift hφ y)]
    calc |∫ w, (φ (x + w) - φ (y + w)) ∂(stdGauss d)|
        ≤ ∫ w, |φ (x + w) - φ (y + w)| ∂(stdGauss d) := abs_integral_le_integral_abs
      _ ≤ ∫ _w, K * ‖x - y‖ ∂(stdGauss d) := by
          refine integral_mono (((integrable_hasPolyGrowth_shift hφ x).sub
            (integrable_hasPolyGrowth_shift hφ y)).abs) (integrable_const _) fun w => ?_
          have h := hlip (x + w) (y + w)
          simpa [add_sub_add_right_eq_sub] using h
      _ = K * ‖x - y‖ := by simp
  by_cases h0 : gaussGrad φ z = 0
  · simp [h0, hK]
  · let u := ‖gaussGrad φ z‖⁻¹ • gaussGrad φ z
    have hu : ‖u‖ = 1 := by
      rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr (norm_nonneg _)),
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr h0)]
    have hderiv := hasDerivAt_gaussSmooth_line hφ z u 0
    have hval : inner ℝ (gaussGrad φ (z + (0 : ℝ) • u)) u = ‖gaussGrad φ z‖ := by
      simp only [zero_smul, add_zero, u, real_inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [norm_ne_zero_iff.mpr h0]
    rw [hval] at hderiv
    refine le_of_tendsto hderiv.tendsto_slope_zero_right ?_
    filter_upwards [self_mem_nhdsWithin] with h hh
    simp only [zero_add, zero_smul, add_zero, smul_eq_mul, inv_mul_eq_div]
    have h1 := hG_lip (z + h • u) z
    have hsub : z + h • u - z = h • u := by abel
    rw [hsub, norm_smul, Real.norm_of_nonneg hh.le, hu, mul_one] at h1
    have hle : gaussSmooth φ (z + h • u) - gaussSmooth φ z ≤ K * h :=
      le_trans (le_abs_self _) h1
    exact (div_le_iff₀ hh).mpr hle

/-- Nonsmooth Lipschitz Hessian bound: if `φ` is `K`-Lipschitz, `|gaussHessBilin φ z u v| ≤ K ‖u‖ ‖v‖`. -/
lemma abs_gaussHessBilin_le_of_lipschitz {φ : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖) (z u v : EuclideanSpace ℝ (Fin d)) :
    |gaussHessBilin φ z u v| ≤ K * ‖u‖ * ‖v‖ := by
  have hφ := hasPolyGrowth_of_lipschitz hK hlip
  have happrox : ∀ ε : ℝ, 0 < ε → |gaussHessBilin (fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)) z u v| ≤
      K * ‖u‖ * ‖v‖ := by
    intro ε hε
    let φε : EuclideanSpace ℝ (Fin d) → ℝ := fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)
    let ψε : EuclideanSpace ℝ (Fin d) → ℝ := fun x => φ (ε • x)
    have hψε_lip : ∀ x y, |ψε x - ψε y| ≤ (K * ε) * ‖x - y‖ := fun x y => by
      dsimp [ψε]
      have h := hlip (ε • x) (ε • y)
      rw [← smul_sub, norm_smul, Real.norm_of_nonneg hε.le] at h
      linarith
    have hψε_poly := hasPolyGrowth_of_lipschitz (mul_nonneg hK hε.le) hψε_lip
    have hφε_eq : φε = fun x => gaussSmooth ψε (ε⁻¹ • x) := by
      ext x; dsimp [φε, gaussSmooth, ψε]
      congr 1; ext w'; rw [smul_add, smul_inv_smul₀ hε.ne']
    let gε : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun x => ε⁻¹ • gaussGrad ψε (ε⁻¹ • x)
    have hφε_lip : ∀ x y, |φε x - φε y| ≤ K * ‖x - y‖ := fun x y => by
      rw [hφε_eq]
      dsimp only
      have h1 : ∀ a b, |gaussSmooth ψε a - gaussSmooth ψε b| ≤ (K * ε) * ‖a - b‖ := by
        intro a b; unfold gaussSmooth
        rw [← integral_sub (integrable_hasPolyGrowth_shift hψε_poly a)
          (integrable_hasPolyGrowth_shift hψε_poly b)]
        calc |∫ w, (ψε (a + w) - ψε (b + w)) ∂(stdGauss d)|
            ≤ ∫ w, |ψε (a + w) - ψε (b + w)| ∂(stdGauss d) := abs_integral_le_integral_abs
          _ ≤ ∫ _w, (K * ε) * ‖a - b‖ ∂(stdGauss d) :=
              integral_mono (((integrable_hasPolyGrowth_shift hψε_poly a).sub
                (integrable_hasPolyGrowth_shift hψε_poly b)).abs) (integrable_const _) fun w => by
                simpa [add_sub_add_right_eq_sub] using hψε_lip (a + w) (b + w)
          _ = (K * ε) * ‖a - b‖ := by simp
      have h2 := h1 (ε⁻¹ • x) (ε⁻¹ • y)
      rw [← smul_sub, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hε.le)] at h2
      have hcancel : K * ε * (ε⁻¹ * ‖x - y‖) = K * ‖x - y‖ := by field_simp [hε.ne']
      linarith
    have hφε_poly := hasPolyGrowth_of_lipschitz hK hφε_lip
    have hdiff : ∀ x, HasFDerivAt φε (innerSL ℝ (gε x)) x := fun x => by
      rw [hφε_eq]
      have hscale : HasFDerivAt (fun x' : EuclideanSpace ℝ (Fin d) => ε⁻¹ • x')
          (ε⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x :=
        (hasFDerivAt_id x).const_smul ε⁻¹
      have hc := (hasFDerivAt_gaussSmooth hψε_poly (ε⁻¹ • x)).comp x hscale
      exact hc.congr_fderiv (by
        ext w
        simp only [gε, ContinuousLinearMap.comp_apply, smul_apply, ContinuousLinearMap.id_apply,
          innerSL_apply_apply, real_inner_smul_left, real_inner_smul_right])
    have hgε_bd : ∀ x, ‖gε x‖ ≤ K := fun x => by
      dsimp [gε]
      rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hε.le)]
      have h1 := norm_gaussGrad_le_of_lipschitz (mul_nonneg hK hε.le) hψε_lip (ε⁻¹ • x)
      calc ε⁻¹ * ‖gaussGrad ψε (ε⁻¹ • x)‖ ≤ ε⁻¹ * (K * ε) :=
            mul_le_mul_of_nonneg_left h1 (inv_nonneg.mpr hε.le)
        _ = K := by field_simp [hε.ne']
    have hgε_cont : Continuous gε := by
      have hcoord : Continuous (fun x => (gε x).ofLp) := by
        refine continuous_pi fun i => ?_
        have hci : Continuous (fun x => inner ℝ (gaussGrad ψε x) (EuclideanSpace.single i (1 : ℝ))) :=
          continuous_iff_continuousAt.mpr fun x =>
            (hasFDerivAt_gaussGrad_inner hψε_poly x (EuclideanSpace.single i (1 : ℝ))).continuousAt
        have heq : (fun x => (gε x).ofLp i) =
            fun x => ε⁻¹ * inner ℝ (gaussGrad ψε (ε⁻¹ • x)) (EuclideanSpace.single i (1 : ℝ)) := by
          ext x
          simp [gε, EuclideanSpace.inner_single_right]
        rw [heq]
        exact continuous_const.mul (hci.comp (continuous_id.const_smul ε⁻¹))
      have hto : gε = (EuclideanSpace.equiv (Fin d) ℝ).symm ∘ (fun x => (gε x).ofLp) := by
        ext x i; rfl
      rw [hto]
      exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp hcoord
    have hgε_poly : HasPolyGrowth (fun x => ‖gε x‖) :=
      hasPolyGrowth_of_bounded hgε_cont.norm.measurable hK (fun x => by
        rw [abs_of_nonneg (norm_nonneg _)]; exact hgε_bd x)
    rw [gaussHessBilin_eq_integral_fderiv hφε_poly hgε_cont hgε_poly hdiff z u v]
    have hint_abs : Integrable (fun w => |inner ℝ (gε (z + w)) u * inner ℝ v w|) (stdGauss d) := by
      have hmeas_a : Measurable (fun w => |inner ℝ (gε (z + w)) u * inner ℝ v w|) :=
        ((((innerSL ℝ).flip u).continuous.comp (hgε_cont.comp (continuous_const.add continuous_id))).mul
          (innerSL ℝ v).continuous).abs.measurable
      refine Integrable.mono' ((stdGauss_integrable_norm_pow d 1).const_mul (K * ‖u‖ * ‖v‖))
        hmeas_a.aestronglyMeasurable ?_
      filter_upwards with w
      rw [Real.norm_eq_abs, abs_abs, abs_mul, pow_one]
      have h1 : |inner ℝ (gε (z + w)) u| ≤ K * ‖u‖ :=
        le_trans (abs_real_inner_le_norm _ _) (mul_le_mul_of_nonneg_right (hgε_bd _) (norm_nonneg u))
      have h2 : |inner ℝ v w| ≤ ‖v‖ * ‖w‖ := abs_real_inner_le_norm v w
      calc |inner ℝ (gε (z + w)) u| * |inner ℝ v w|
          ≤ (K * ‖u‖) * (‖v‖ * ‖w‖) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
        _ = K * ‖u‖ * ‖v‖ * ‖w‖ := by ring
    calc |∫ w, inner ℝ (gε (z + w)) u * inner ℝ v w ∂(stdGauss d)|
        ≤ ∫ w, |inner ℝ (gε (z + w)) u * inner ℝ v w| ∂(stdGauss d) := abs_integral_le_integral_abs
      _ ≤ ∫ w, (K * ‖u‖) * |inner ℝ v w| ∂(stdGauss d) := by
          refine integral_mono hint_abs ?_ fun w => ?_
          · refine Integrable.mono' ((stdGauss_integrable_norm_pow d 1).const_mul (K * ‖u‖ * ‖v‖))
              (continuous_const.mul (innerSL ℝ v).continuous.abs).aestronglyMeasurable ?_
            filter_upwards with w
            rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_one]
            calc K * ‖u‖ * |inner ℝ v w| ≤ K * ‖u‖ * (‖v‖ * ‖w‖) :=
                  mul_le_mul_of_nonneg_left (abs_real_inner_le_norm v w) (by positivity)
              _ = K * ‖u‖ * ‖v‖ * ‖w‖ := by ring
          · rw [abs_mul]
            exact mul_le_mul_of_nonneg_right
              (le_trans (abs_real_inner_le_norm _ _)
                (mul_le_mul_of_nonneg_right (hgε_bd _) (norm_nonneg u))) (abs_nonneg _)
      _ = K * ‖u‖ * ∫ w, |inner ℝ v w| ∂(stdGauss d) := integral_const_mul _ _
      _ ≤ K * ‖u‖ * ‖v‖ := mul_le_mul_of_nonneg_left (stdGauss_integral_abs_inner_le v) (by positivity)
  have hdiff_bound : ∀ ε : ℝ, 0 < ε →
      |gaussHessBilin (fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)) z u v -
          gaussHessBilin φ z u v| ≤
        K * ε * Real.sqrt d * (2 * ‖u‖ * ‖v‖) := by
    intro ε hε
    let φε : EuclideanSpace ℝ (Fin d) → ℝ := fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)
    have hpt : ∀ x, |φε x - φ x| ≤ K * ε * Real.sqrt d := fun x => by
      have hint_e : Integrable (fun w' => φ (x + ε • w')) (stdGauss d) := by
        have hψ := hasPolyGrowth_of_lipschitz (mul_nonneg hK hε.le) (fun a b => by
          have := hlip (ε • a) (ε • b)
          rw [← smul_sub, norm_smul, Real.norm_of_nonneg hε.le] at this; linarith)
        have heq : (fun w' => φ (x + ε • w')) = fun w' => φ (ε • (ε⁻¹ • x + w')) := by
          ext w'; rw [smul_add, smul_inv_smul₀ hε.ne']
        rw [heq]; exact integrable_hasPolyGrowth_shift hψ (ε⁻¹ • x)
      have hconst : φ x = ∫ _w', φ x ∂(stdGauss d) := by simp
      dsimp [φε]
      rw [hconst, ← integral_sub hint_e (integrable_const _)]
      calc |∫ w', (φ (x + ε • w') - φ x) ∂(stdGauss d)|
          ≤ ∫ w', |φ (x + ε • w') - φ x| ∂(stdGauss d) := abs_integral_le_integral_abs
        _ ≤ ∫ w', (K * ε) * ‖w'‖ ∂(stdGauss d) := by
            refine integral_mono ((hint_e.sub (integrable_const _)).abs)
              ((stdGauss_integrable_norm_pow d 1 |>.congr (Filter.Eventually.of_forall fun w => by simp)).const_mul _)
              fun w' => ?_
            have h := hlip (x + ε • w') x
            simpa [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg hε.le, mul_assoc] using h
        _ = K * ε * ∫ w', ‖w'‖ ∂(stdGauss d) := integral_const_mul _ _
        _ ≤ K * ε * Real.sqrt d := mul_le_mul_of_nonneg_left (stdGauss_integral_norm_le d) (by positivity)
    have hquad_bd : ∀ w : EuclideanSpace ℝ (Fin d),
        |inner ℝ u w * inner ℝ v w - inner ℝ u v| ≤ ‖u‖ * ‖v‖ * (1 + ‖w‖ ^ 2) := fun w => by
      have h1 := abs_real_inner_le_norm u w
      have h2 := abs_real_inner_le_norm v w
      have h3 := abs_real_inner_le_norm u v
      have htri := abs_sub (inner ℝ u w * inner ℝ v w) (inner ℝ u v)
      rw [abs_mul] at htri
      have hprod : |inner ℝ u w| * |inner ℝ v w| ≤ ‖u‖ * ‖v‖ * ‖w‖ ^ 2 := by
        calc |inner ℝ u w| * |inner ℝ v w| ≤ (‖u‖ * ‖w‖) * (‖v‖ * ‖w‖) :=
              mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
          _ = ‖u‖ * ‖v‖ * ‖w‖ ^ 2 := by ring
      linarith
    have hint_diff : Integrable (fun w => |inner ℝ u w * inner ℝ v w - inner ℝ u v|) (stdGauss d) := by
      have hmeas_q : Measurable (fun w => |inner ℝ u w * inner ℝ v w - inner ℝ u v|) :=
        (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).abs.measurable
      refine Integrable.mono'
        (((integrable_const (1 : ℝ)).add (stdGauss_integrable_norm_pow d 2)).const_mul (‖u‖ * ‖v‖))
        hmeas_q.aestronglyMeasurable ?_
      filter_upwards with w
      dsimp only [Pi.add_apply]
      rw [Real.norm_eq_abs, abs_abs]
      exact hquad_bd w
    have hint_q : ∫ w, |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂(stdGauss d) ≤ 2 * ‖u‖ * ‖v‖ := by
      have htri : ∀ w, |inner ℝ u w * inner ℝ v w - inner ℝ u v| ≤
          |inner ℝ u w * inner ℝ v w| + |inner ℝ u v| := fun w => abs_sub _ _
      have hint_uv : Integrable (fun w => |inner ℝ u w * inner ℝ v w|) (stdGauss d) := by
        refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖u‖ * ‖v‖))
          ((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).abs.aestronglyMeasurable ?_
        filter_upwards with w
        rw [Real.norm_eq_abs, abs_abs, abs_mul]
        calc |inner ℝ u w| * |inner ℝ v w| ≤ (‖u‖ * ‖w‖) * (‖v‖ * ‖w‖) :=
              mul_le_mul (abs_real_inner_le_norm u w) (abs_real_inner_le_norm v w) (abs_nonneg _) (by positivity)
          _ = ‖u‖ * ‖v‖ * ‖w‖ ^ 2 := by ring
      have hcs : ∫ w, |inner ℝ u w * inner ℝ v w| ∂(stdGauss d) ≤ ‖u‖ * ‖v‖ := by
        by_cases hu0 : ‖u‖ = 0
        · have hu' : u = 0 := norm_eq_zero.mp hu0
          simp [hu']
        · by_cases hv0 : ‖v‖ = 0
          · have hv' : v = 0 := norm_eq_zero.mp hv0
            simp [hv']
          · have hu_pos : 0 < ‖u‖ := lt_of_le_of_ne (norm_nonneg u) (Ne.symm hu0)
            have hv_pos : 0 < ‖v‖ := lt_of_le_of_ne (norm_nonneg v) (Ne.symm hv0)
            have ham : ∀ w, |inner ℝ u w * inner ℝ v w| ≤
                (‖v‖ / (2 * ‖u‖)) * (inner ℝ u w * inner ℝ u w) +
                (‖u‖ / (2 * ‖v‖)) * (inner ℝ v w * inner ℝ v w) := by
              intro w
              have hsq : 0 ≤ (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w| -
                  Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|) ^ 2 := sq_nonneg _
              have hprod_sq : Real.sqrt (‖v‖ / ‖u‖) * Real.sqrt (‖u‖ / ‖v‖) = 1 := by
                rw [← Real.sqrt_mul (by positivity)]
                have : ‖v‖ / ‖u‖ * (‖u‖ / ‖v‖) = 1 := by field_simp [hu_pos.ne', hv_pos.ne']
                rw [this, Real.sqrt_one]
              rw [abs_mul]
              have hexp : (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w| -
                    Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|) ^ 2 =
                  (‖v‖ / ‖u‖) * (inner ℝ u w * inner ℝ u w) +
                  (‖u‖ / ‖v‖) * (inner ℝ v w * inner ℝ v w) -
                  2 * (|inner ℝ u w| * |inner ℝ v w|) := by
                have h1 : (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w|) ^ 2 =
                    (‖v‖ / ‖u‖) * (inner ℝ u w * inner ℝ u w) := by
                  rw [mul_pow, Real.sq_sqrt (by positivity), sq_abs, sq]
                have h2 : (Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|) ^ 2 =
                    (‖u‖ / ‖v‖) * (inner ℝ v w * inner ℝ v w) := by
                  rw [mul_pow, Real.sq_sqrt (by positivity), sq_abs, sq]
                have h3 : 2 * (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w|) *
                    (Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|) =
                    2 * (|inner ℝ u w| * |inner ℝ v w|) := by
                  calc 2 * (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w|) *
                        (Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|)
                      = 2 * (Real.sqrt (‖v‖ / ‖u‖) * Real.sqrt (‖u‖ / ‖v‖)) *
                          (|inner ℝ u w| * |inner ℝ v w|) := by ring
                    _ = 2 * (|inner ℝ u w| * |inner ℝ v w|) := by rw [hprod_sq]; ring
                linarith [sub_sq (Real.sqrt (‖v‖ / ‖u‖) * |inner ℝ u w|)
                  (Real.sqrt (‖u‖ / ‖v‖) * |inner ℝ v w|)]
              linarith [show (‖v‖ / (2 * ‖u‖)) * (inner ℝ u w * inner ℝ u w) +
                  (‖u‖ / (2 * ‖v‖)) * (inner ℝ v w * inner ℝ v w) =
                  ((‖v‖ / ‖u‖) * (inner ℝ u w * inner ℝ u w) +
                  (‖u‖ / ‖v‖) * (inner ℝ v w * inner ℝ v w)) / 2 by ring]
            have hint_u2 : Integrable (fun w => inner ℝ u w * inner ℝ u w) (stdGauss d) := by
              refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖u‖ ^ 2))
                ((innerSL ℝ u).continuous.mul (innerSL ℝ u).continuous).aestronglyMeasurable ?_
              filter_upwards with w
              rw [Real.norm_eq_abs, abs_mul]
              have := abs_real_inner_le_norm u w
              nlinarith [abs_nonneg (inner ℝ u w), norm_nonneg u, norm_nonneg w]
            have hint_v2 : Integrable (fun w => inner ℝ v w * inner ℝ v w) (stdGauss d) := by
              refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖v‖ ^ 2))
                ((innerSL ℝ v).continuous.mul (innerSL ℝ v).continuous).aestronglyMeasurable ?_
              filter_upwards with w
              rw [Real.norm_eq_abs, abs_mul]
              have := abs_real_inner_le_norm v w
              nlinarith [abs_nonneg (inner ℝ v w), norm_nonneg v, norm_nonneg w]
            calc ∫ w, |inner ℝ u w * inner ℝ v w| ∂(stdGauss d)
                ≤ ∫ w, ((‖v‖ / (2 * ‖u‖)) * (inner ℝ u w * inner ℝ u w) +
                    (‖u‖ / (2 * ‖v‖)) * (inner ℝ v w * inner ℝ v w)) ∂(stdGauss d) :=
                  integral_mono hint_uv ((hint_u2.const_mul _).add (hint_v2.const_mul _)) ham
              _ = (‖v‖ / (2 * ‖u‖)) * inner ℝ u u + (‖u‖ / (2 * ‖v‖)) * inner ℝ v v := by
                  rw [integral_add (hint_u2.const_mul _) (hint_v2.const_mul _),
                    integral_const_mul, integral_const_mul,
                    stdGauss_integral_inner_mul, stdGauss_integral_inner_mul]
              _ = ‖u‖ * ‖v‖ := by
                  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
                  field_simp [hu_pos.ne', hv_pos.ne']; ring
      calc ∫ w, |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂(stdGauss d)
          ≤ ∫ w, (|inner ℝ u w * inner ℝ v w| + |inner ℝ u v|) ∂(stdGauss d) :=
            integral_mono hint_diff (hint_uv.add (integrable_const _)) htri
        _ = (∫ w, |inner ℝ u w * inner ℝ v w| ∂(stdGauss d)) + |inner ℝ u v| := by
            rw [integral_add hint_uv (integrable_const _)]; simp
        _ ≤ ‖u‖ * ‖v‖ + ‖u‖ * ‖v‖ := add_le_add hcs (abs_real_inner_le_norm u v)
        _ = 2 * ‖u‖ * ‖v‖ := by ring
    have hint_poly_q : ∀ {ψ : EuclideanSpace ℝ (Fin d) → ℝ}, HasPolyGrowth ψ →
        Integrable (fun w => ψ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)) (stdGauss d) := by
      intro ψ ⟨hm, C', k', hC', hb'⟩
      refine Integrable.mono'
        ((integrable_pow_one_add_norm d (k' + 2)).const_mul (C' * (1 + ‖z‖) ^ k' * (‖u‖ * ‖v‖)))
        ((hm.comp (continuous_const.add continuous_id).measurable).mul
          (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).measurable).aestronglyMeasurable ?_
      filter_upwards with w
      rw [Real.norm_eq_abs, abs_mul]
      have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
        have := norm_add_le z w; nlinarith [norm_nonneg z, norm_nonneg w]
      have h1 : |ψ (z + w)| ≤ C' * (1 + ‖z‖) ^ k' * (1 + ‖w‖) ^ k' := by
        calc |ψ (z + w)| ≤ C' * (1 + ‖z + w‖) ^ k' := hb' _
          _ ≤ C' * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k' :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k') hC'
          _ = C' * (1 + ‖z‖) ^ k' * (1 + ‖w‖) ^ k' := by rw [mul_pow]; ring
      have h2 : |inner ℝ u w * inner ℝ v w - inner ℝ u v| ≤ ‖u‖ * ‖v‖ * (1 + ‖w‖) ^ 2 := by
        calc |inner ℝ u w * inner ℝ v w - inner ℝ u v|
            ≤ ‖u‖ * ‖v‖ * (1 + ‖w‖ ^ 2) := hquad_bd w
          _ ≤ ‖u‖ * ‖v‖ * (1 + ‖w‖) ^ 2 :=
              mul_le_mul_of_nonneg_left (by nlinarith [norm_nonneg w]) (mul_nonneg (norm_nonneg u) (norm_nonneg v))
      calc |ψ (z + w)| * |inner ℝ u w * inner ℝ v w - inner ℝ u v|
          ≤ (C' * (1 + ‖z‖) ^ k' * (1 + ‖w‖) ^ k') * (‖u‖ * ‖v‖ * (1 + ‖w‖) ^ 2) :=
            mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
        _ = C' * (1 + ‖z‖) ^ k' * (‖u‖ * ‖v‖) * (1 + ‖w‖) ^ (k' + 2) := by rw [pow_add]; ring
    have hφε_poly : HasPolyGrowth φε := by
      have hφε_lip : ∀ x y, |φε x - φε y| ≤ K * ‖x - y‖ := fun x y => by
        have h1 : ∀ a, Integrable (fun w' => φ (a + ε • w')) (stdGauss d) := fun a => by
          have hψ := hasPolyGrowth_of_lipschitz (mul_nonneg hK hε.le) (fun p q => by
            have := hlip (ε • p) (ε • q)
            rw [← smul_sub, norm_smul, Real.norm_of_nonneg hε.le] at this; linarith)
          have heq : (fun w' => φ (a + ε • w')) = fun w' => φ (ε • (ε⁻¹ • a + w')) := by
            ext w'; rw [smul_add, smul_inv_smul₀ hε.ne']
          rw [heq]; exact integrable_hasPolyGrowth_shift hψ (ε⁻¹ • a)
        dsimp [φε]
        rw [← integral_sub (h1 x) (h1 y)]
        calc |∫ w', (φ (x + ε • w') - φ (y + ε • w')) ∂(stdGauss d)|
            ≤ ∫ w', |φ (x + ε • w') - φ (y + ε • w')| ∂(stdGauss d) := abs_integral_le_integral_abs
          _ ≤ ∫ _w', K * ‖x - y‖ ∂(stdGauss d) :=
              integral_mono (((h1 x).sub (h1 y)).abs) (integrable_const _) fun w' => by
                simpa [add_sub_add_right_eq_sub] using hlip (x + ε • w') (y + ε • w')
          _ = K * ‖x - y‖ := by simp
      exact hasPolyGrowth_of_lipschitz hK hφε_lip
    have hint_h1 := hint_poly_q hφε_poly
    have hint_h2 := hint_poly_q hφ
    unfold gaussHessBilin
    rw [← integral_sub hint_h1 hint_h2]
    calc |∫ w, (φε (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v) -
            φ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)) ∂(stdGauss d)|
        ≤ ∫ w, |φε (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v) -
            φ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)| ∂(stdGauss d) :=
          abs_integral_le_integral_abs
      _ ≤ ∫ w, (K * ε * Real.sqrt d) * |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂(stdGauss d) := by
          refine integral_mono ((hint_h1.sub hint_h2).abs) (hint_diff.const_mul _) fun w => ?_
          rw [← sub_mul, abs_mul]
          exact mul_le_mul_of_nonneg_right (hpt (z + w)) (abs_nonneg _)
      _ = K * ε * Real.sqrt d * ∫ w, |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂(stdGauss d) :=
          integral_const_mul _ _
      _ ≤ K * ε * Real.sqrt d * (2 * ‖u‖ * ‖v‖) :=
          mul_le_mul_of_nonneg_left hint_q (by positivity)
  by_contra hgt
  push Not at hgt
  set gap := |gaussHessBilin φ z u v| - K * ‖u‖ * ‖v‖
  have hgap : 0 < gap := sub_pos.mpr hgt
  let M := K * Real.sqrt d * (2 * ‖u‖ * ‖v‖) + 1
  have hM : 0 < M := by positivity
  let ε := gap / (2 * M)
  have hε : 0 < ε := by positivity
  have h1 := happrox ε hε
  have h2 := hdiff_bound ε hε
  have htri : |gaussHessBilin φ z u v| -
      |gaussHessBilin (fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)) z u v| ≤
        |gaussHessBilin (fun x => ∫ w', φ (x + ε • w') ∂(stdGauss d)) z u v - gaussHessBilin φ z u v| := by
    rw [abs_sub_comm]
    exact abs_sub_abs_le_abs_sub _ _
  have h3 : K * ε * Real.sqrt d * (2 * ‖u‖ * ‖v‖) ≤ ε * M := by
    dsimp [M]; nlinarith [hε.le]
  have h4 : ε * M = gap / 2 := by dsimp [ε]; field_simp [hM.ne']
  linarith

end GaussianSmoothing

end ML2BCO
