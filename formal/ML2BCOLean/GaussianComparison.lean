module

public import Mathlib.Analysis.Convex.Integral
public import ML2BCOLean.GaussianTools
public import ML2BCOLean.MatrixTools
public import ML2BCOLean.OUTransport
public import ML2BCOLean.PotentialJ

/-!
# Pisier's Convex Gaussian Comparison and Pure Langevin Fluctuations (Section 7.3b)

This module proves the Gaussian comparison inequality (`eq:comparison`, `main.tex` lines 1619–1647)
and applies it to the pure discretized Langevin chain `langChain`:

1. `stdGauss_integrable_exp_mul_norm`: exponential-linear growth integrability under `stdGauss`.
2. `gaussian_linear_convex_dom`: for any `A : Matrix (Fin d) (Fin m) ℝ` with `matOpNorm A ≤ b` and
   convex continuous `Φ ≥ 0` of exponential-linear growth, `E[Φ(A Y)] ≤ E[Φ(b W)]`.
3. `gaussian_pisier_comparison` (`eq:comparison`): for any `b`-Lipschitz `T : ℝ^m → ℝ^d` and
   convex continuous `Φ ≥ 0` of exponential-linear growth,
   `E[Φ(T(Z) - E[T(Z)])] ≤ E[Φ((π / 2) b W)]`.
4. `gaussian_pisier_scalar_mgf` & `gaussian_pisier_scalar_tail`: scalar centered MGF bound
   `E[exp(s (F(Z) - E[F(Z)]))] ≤ exp((π² / 8) b² s²)` and sub-Gaussian tail.
5. `gaussian_pisier_vector_supp_tail`: support-functional deviation bound on any bounded set `S₀ ∋ 0`.
6. `finProdToEuc` & `gaussPi_map_finProdToEuc`: flattening `gaussPi d n` onto `stdGauss (n * d)`.
7. `langChain_lipschitz_in_noise` & `langChain_fluctuation_tails`: `√(2 θ)`-Lipschitzness of
   `langChain` in its Gaussian innovations, plus exponential tail bounds on `S₀`, Euclidean norm,
   and 1D directions, together with finite-time mean convergence to stationarity.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal Matrix

namespace ML2BCO

/-! ### Part 1: Exponential-Linear Integrability & Linear-Algebraic Gaussian Dominance -/

section LinearGaussianDom

lemma stdGauss_integrable_exp_mul_norm (d : ℕ) (α : ℝ) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (α * ‖w‖)) (stdGauss d) := by
  refine Integrable.mono' ((stdGauss_integrable_exp_quarter_norm_sq d).const_mul (Real.exp (α ^ 2)))
    (Real.continuous_exp.comp (continuous_const.mul continuous_norm)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_add]
  refine Real.exp_le_exp.mpr ?_
  nlinarith [sq_nonneg (‖w‖ / 2 - α)]

lemma stdGauss_integrable_of_exp_linear {d : ℕ} {Φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hΦ_meas : Measurable Φ) {C α : ℝ} (_hC : 0 ≤ C) (_hα : 0 ≤ α)
    (hbd : ∀ x, |Φ x| ≤ C * Real.exp (α * ‖x‖)) :
    Integrable Φ (stdGauss d) :=
  Integrable.mono' ((stdGauss_integrable_exp_mul_norm d α).const_mul C) hΦ_meas.aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs]; exact hbd w)

/-- Matrix representation of a continuous linear map `L : ℝ^m →L[ℝ] ℝ^d`. -/
noncomputable def clmToMat {m d : ℕ}
    (L : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d)) : Matrix (Fin d) (Fin m) ℝ :=
  Matrix.of fun i j => (L (EuclideanSpace.single j (1 : ℝ))) i

lemma matApply_clmToMat {m d : ℕ}
    (L : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (v : EuclideanSpace ℝ (Fin m)) :
    matApply (clmToMat L) v = L v := by
  have hv : v = ∑ j : Fin m, v.ofLp j • EuclideanSpace.single j (1 : ℝ) := by
    ext k
    simp [EuclideanSpace.single, Pi.single_apply]
  conv_rhs => rw [hv, map_sum]
  ext i
  simp [matApply_apply, clmToMat, map_smul, mul_comm]

lemma matOpNorm_clmToMat {m d : ℕ}
    (L : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d)) :
    matOpNorm (clmToMat L) = ‖L‖ := by
  have hclm : matCLM (clmToMat L) = L := ContinuousLinearMap.ext fun v => matApply_clmToMat L v
  unfold matOpNorm; rw [hclm]

/-- If `matOpNorm A ≤ b` (`b ≥ 0`), then `Q = b² I - A Aᵀ` is symmetric PSD, and for `B = matSqrt Q`,
`A Y + B V` has the same law as `b • W` when `(Y, V) ~ stdGauss m × stdGauss d`. -/
lemma stdGauss_map_matApply_add_matSqrt {m d : ℕ} {A : Matrix (Fin d) (Fin m) ℝ} {b : ℝ}
    (_hb : 0 ≤ b) (hA : matOpNorm A ≤ b) :
    let Q : Matrix (Fin d) (Fin d) ℝ := (b ^ 2) • (1 : Matrix (Fin d) (Fin d) ℝ) - A * Aᵀ
    let B : Matrix (Fin d) (Fin d) ℝ := matSqrt Q
    Q.PosSemidef ∧
    ((stdGauss m).prod (stdGauss d)).map (fun p => matApply A p.1 + matApply B p.2) =
      (stdGauss d).map (fun w => b • w) := by
  intro Q B
  have hAAT_H : (A * Aᵀ).IsHermitian := by
    ext i j
    simp only [Matrix.conjTranspose_apply, Matrix.mul_apply, Matrix.transpose_apply, star_trivial]
    refine Finset.sum_congr rfl fun k _ => mul_comm _ _
  have h1_H : ((b ^ 2) • (1 : Matrix (Fin d) (Fin d) ℝ)).IsHermitian := by
    ext i j
    by_cases h : i = j
    · subst h; simp
    · simp [Matrix.conjTranspose_apply, h, Ne.symm h]
  have hQ_H : Q.IsHermitian := h1_H.sub hAAT_H
  have hQ_psd : Q.PosSemidef := by
    rw [Matrix.posSemidef_iff_dotProduct_mulVec]
    refine ⟨hQ_H, fun u => ?_⟩
    set v : EuclideanSpace ℝ (Fin d) := (WithLp.equiv 2 (Fin d → ℝ)).symm u
    have hv_of : v.ofLp = u := rfl
    have hdot : star u ⬝ᵥ Q.mulVec u = b ^ 2 * ‖v‖ ^ 2 - ‖matApply Aᵀ v‖ ^ 2 := by
      have h1 : star u ⬝ᵥ Q.mulVec u = inner ℝ v (matApply Q v) := by
        rw [inner_matApply_eq_dotProduct]; simp [hv_of, star_trivial]
      rw [h1]
      dsimp [Q]
      rw [matApply_mat_sub, matApply_mat_smul, matApply_one, inner_sub_right, real_inner_smul_right,
        real_inner_self_eq_norm_sq, matApply_mul, inner_matApply_transpose, real_inner_self_eq_norm_sq]
    rw [hdot]
    have hAt : ‖matApply Aᵀ v‖ ≤ b * ‖v‖ := by
      calc ‖matApply Aᵀ v‖ ≤ matOpNorm Aᵀ * ‖v‖ := norm_matApply_le Aᵀ v
        _ = matOpNorm A * ‖v‖ := by rw [matOpNorm_transpose]
        _ ≤ b * ‖v‖ := mul_le_mul_of_nonneg_right hA (norm_nonneg v)
    have hsq := sq_le_sq' (by linarith [norm_nonneg (matApply Aᵀ v)]) hAt
    rw [mul_pow] at hsq
    linarith
  refine ⟨hQ_psd, ?_⟩
  have hB_H : B.IsHermitian := matSqrt_isHermitian Q
  have hB_T : Bᵀ = B := by
    ext i j
    simpa [Matrix.conjTranspose_apply, star_trivial] using congrFun (congrFun hB_H i) j
  have hBBT : B * Bᵀ = Q := by rw [hB_T]; exact matSqrt_mul_self hQ_psd
  have hsum_mat : A * Aᵀ + B * Bᵀ = (b ^ 2) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    rw [hBBT]; dsimp [Q]; abel
  have hmeas_lhs : Measurable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
      matApply A p.1 + matApply B p.2) :=
    ((continuous_matApply A).comp continuous_fst).add ((continuous_matApply B).comp continuous_snd) |>.measurable
  have hmeas_rhs : Measurable (fun w : EuclideanSpace ℝ (Fin d) => b • w) :=
    (continuous_const_smul b).measurable
  have hprob_l : IsProbabilityMeasure (((stdGauss m).prod (stdGauss d)).map
      (fun p => matApply A p.1 + matApply B p.2)) :=
    ⟨by rw [Measure.map_apply hmeas_lhs MeasurableSet.univ]; simp⟩
  have hprob_r : IsProbabilityMeasure ((stdGauss d).map (fun w => b • w)) :=
    ⟨by rw [Measure.map_apply hmeas_rhs MeasurableSet.univ]; simp⟩
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have hcont_exp : Continuous (fun x : EuclideanSpace ℝ (Fin d) =>
      Complex.exp (↑(inner ℝ x t) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp ((innerSL ℝ).flip t).continuous).mul continuous_const)
  rw [charFun_apply, charFun_apply,
    MeasureTheory.integral_map hmeas_lhs.aemeasurable hcont_exp.aestronglyMeasurable,
    MeasureTheory.integral_map hmeas_rhs.aemeasurable hcont_exp.aestronglyMeasurable]
  have hsplit : (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
      Complex.exp (↑(inner ℝ (matApply A p.1 + matApply B p.2) t) * Complex.I)) =
      fun p => Complex.exp (↑(inner ℝ p.1 (matApply Aᵀ t)) * Complex.I) *
        Complex.exp (↑(inner ℝ p.2 (matApply Bᵀ t)) * Complex.I) := funext fun p => by
    have hA1 : inner ℝ (matApply A p.1) t = inner ℝ p.1 (matApply Aᵀ t) := by
      rw [real_inner_comm, inner_matApply_transpose, real_inner_comm]
    have hB1 : inner ℝ (matApply B p.2) t = inner ℝ p.2 (matApply Bᵀ t) := by
      rw [real_inner_comm, inner_matApply_transpose, real_inner_comm]
    rw [inner_add_left, hA1, hB1, ← Complex.exp_add]
    push_cast; ring_nf
  rw [hsplit, MeasureTheory.integral_prod_mul
    (f := fun x => Complex.exp (↑(inner ℝ x (matApply Aᵀ t)) * Complex.I))
    (g := fun y => Complex.exp (↑(inner ℝ y (matApply Bᵀ t)) * Complex.I))]
  have hcfA := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin m)) (matApply Aᵀ t)
  have hcfB := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (matApply Bᵀ t)
  have hcfR := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (b • t)
  rw [charFun_apply] at hcfA hcfB hcfR
  have hR_eq : (∫ w, Complex.exp (↑(inner ℝ (b • w) t) * Complex.I) ∂stdGauss d) =
      ∫ w, Complex.exp (↑(inner ℝ w (b • t)) * Complex.I) ∂stdGauss d := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only
    rw [real_inner_smul_left, real_inner_smul_right]
  rw [hcfA, hcfB, hR_eq, hcfR, ← Complex.exp_add]
  have hnorm_sum : ‖matApply Aᵀ t‖ ^ 2 + ‖matApply Bᵀ t‖ ^ 2 = ‖b • t‖ ^ 2 := by
    have h1 : ‖matApply Aᵀ t‖ ^ 2 + ‖matApply Bᵀ t‖ ^ 2 = inner ℝ t (matApply (A * Aᵀ + B * Bᵀ) t) := by
      rw [matApply_mat_add, inner_add_right, matApply_mul, matApply_mul,
        inner_matApply_transpose (A := A), inner_matApply_transpose (A := B),
        real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
    rw [h1, hsum_mat, matApply_mat_smul, matApply_one, real_inner_smul_right,
      real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  have hnorm_c : (‖matApply Aᵀ t‖ : ℂ) ^ 2 + (‖matApply Bᵀ t‖ : ℂ) ^ 2 = (‖b • t‖ : ℂ) ^ 2 := by
    exact_mod_cast hnorm_sum
  congr 1
  linear_combination -(1 / 2 : ℂ) * hnorm_c

/-- Gaussian covariance dominance: for `matOpNorm A ≤ b` and convex continuous `Φ ≥ 0` with
exponential-linear growth, `E[Φ(A Y)] ≤ E[Φ(b W)]`. -/
lemma gaussian_linear_convex_dom {m d : ℕ} {A : Matrix (Fin d) (Fin m) ℝ} {b : ℝ}
    (hb : 0 ≤ b) (hA : matOpNorm A ≤ b) {Φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hΦ_conv : ConvexOn ℝ Set.univ Φ) (hΦ_cont : Continuous Φ) (hΦ_nn : ∀ x, 0 ≤ Φ x)
    {C α : ℝ} (hC : 0 ≤ C) (hα : 0 ≤ α) (hΦ_bd : ∀ x, Φ x ≤ C * Real.exp (α * ‖x‖)) :
    ∫ y, Φ (matApply A y) ∂stdGauss m ≤ ∫ w, Φ (b • w) ∂stdGauss d := by
  let Q : Matrix (Fin d) (Fin d) ℝ := (b ^ 2) • (1 : Matrix (Fin d) (Fin d) ℝ) - A * Aᵀ
  let B : Matrix (Fin d) (Fin d) ℝ := matSqrt Q
  have ⟨_, hlaw⟩ := stdGauss_map_matApply_add_matSqrt hb hA
  have hΦ_A_int : Integrable (fun y => Φ (matApply A y)) (stdGauss m) :=
    stdGauss_integrable_of_exp_linear (hΦ_cont.comp (continuous_matApply A)).measurable
      (C := C) (α := α * b) hC (mul_nonneg hα hb) fun y => by
        rw [abs_of_nonneg (hΦ_nn _)]
        refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
        have := le_trans (norm_matApply_le A y) (mul_le_mul_of_nonneg_right hA (norm_nonneg y))
        nlinarith [hα]
  have hΦ_prod_int : Integrable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
      Φ (matApply A p.1 + matApply B p.2)) ((stdGauss m).prod (stdGauss d)) := by
    have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
        Φ (matApply A p.1 + matApply B p.2)) :=
      hΦ_cont.comp (((continuous_matApply A).comp continuous_fst).add ((continuous_matApply B).comp continuous_snd))
    have hdom : Integrable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
        C * Real.exp ((α * matOpNorm A) * ‖p.1‖) * Real.exp ((α * matOpNorm B) * ‖p.2‖))
        ((stdGauss m).prod (stdGauss d)) :=
      ((stdGauss_integrable_exp_mul_norm m (α * matOpNorm A)).const_mul C).mul_prod
        (stdGauss_integrable_exp_mul_norm d (α * matOpNorm B))
    refine Integrable.mono' hdom hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun p => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
    refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
    have h1 := norm_add_le (matApply A p.1) (matApply B p.2)
    have h2 := norm_matApply_le A p.1
    have h3 := norm_matApply_le B p.2
    nlinarith [hα]
  have hB_int : Integrable (fun v : EuclideanSpace ℝ (Fin d) => matApply B v) (stdGauss d) :=
    (matCLM B).integrable_comp (Integrable.mono'
      ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp))
      continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl))
  have hstd_zero : ∫ v : EuclideanSpace ℝ (Fin d), v ∂stdGauss d = 0 := by
    let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
    have hmap := MeasureTheory.integral_map (μ := stdGauss d) eNeg.continuous.measurable.aemeasurable
      continuous_id.aestronglyMeasurable (f := id)
    rw [stdGauss_map_linearIsometryEquiv eNeg] at hmap
    change ∫ v : EuclideanSpace ℝ (Fin d), v ∂stdGauss d = ∫ v, -v ∂stdGauss d at hmap
    rw [integral_neg] at hmap
    have h2 : (2 : ℝ) • (∫ v : EuclideanSpace ℝ (Fin d), v ∂stdGauss d) = 0 := by
      rw [two_smul]; exact add_eq_zero_iff_eq_neg.mpr hmap
    exact (smul_eq_zero.mp h2).resolve_left (by norm_num)
  have hB_zero : ∫ v, matApply B v ∂stdGauss d = 0 := by
    have h1 := (matCLM B).integral_comp_comm (Integrable.mono'
      ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp))
      continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl))
    change ∫ v, matApply B v ∂stdGauss d = matApply B (∫ v, v ∂stdGauss d) at h1
    rw [h1, hstd_zero, matApply_zero_vec]
  have hjensen : ∀ y : EuclideanSpace ℝ (Fin m),
      Φ (matApply A y) ≤ ∫ v, Φ (matApply A y + matApply B v) ∂stdGauss d := fun y => by
    have hmean : ∫ v, (matApply A y + matApply B v) ∂stdGauss d = matApply A y := by
      rw [integral_add (integrable_const _) hB_int, integral_const, probReal_univ, one_smul, hB_zero, add_zero]
    have hΦ_v_int : Integrable (Φ ∘ fun v => matApply A y + matApply B v) (stdGauss d) :=
      stdGauss_integrable_of_exp_linear
        (hΦ_cont.comp (continuous_const.add (continuous_matApply B))).measurable
        (C := C * Real.exp (α * ‖matApply A y‖)) (α := α * matOpNorm B)
        (by positivity) (mul_nonneg hα (matOpNorm_nonneg B)) fun v => by
          dsimp only [Function.comp_apply]
          rw [abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
          refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
          have h1 := norm_add_le (matApply A y) (matApply B v)
          have h2 := norm_matApply_le B v
          nlinarith [hα]
    have hJ := hΦ_conv.map_integral_le hΦ_cont.continuousOn isClosed_univ
      (Filter.Eventually.of_forall fun _ => Set.mem_univ _)
      ((integrable_const _).add hB_int) hΦ_v_int
    dsimp only [Pi.add_apply] at hJ
    rwa [hmean] at hJ
  have h1 : ∫ y, Φ (matApply A y) ∂stdGauss m ≤
      ∫ p, Φ (matApply A p.1 + matApply B p.2) ∂((stdGauss m).prod (stdGauss d)) := by
    rw [MeasureTheory.integral_prod _ hΦ_prod_int]
    exact integral_mono hΦ_A_int hΦ_prod_int.integral_prod_left hjensen
  have hmeas_l : Measurable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin d) =>
      matApply A p.1 + matApply B p.2) :=
    ((continuous_matApply A).comp continuous_fst).add ((continuous_matApply B).comp continuous_snd) |>.measurable
  have hmeas_r : Measurable (fun w : EuclideanSpace ℝ (Fin d) => b • w) :=
    (continuous_const_smul b).measurable
  have hmap_l := MeasureTheory.integral_map (μ := (stdGauss m).prod (stdGauss d))
    hmeas_l.aemeasurable hΦ_cont.aestronglyMeasurable (f := Φ)
  have hmap_r := MeasureTheory.integral_map (μ := stdGauss d)
    hmeas_r.aemeasurable hΦ_cont.aestronglyMeasurable (f := Φ)
  rw [hlaw] at hmap_l
  have heq : ∫ p, Φ (matApply A p.1 + matApply B p.2) ∂((stdGauss m).prod (stdGauss d)) =
      ∫ w, Φ (b • w) ∂stdGauss d := hmap_l.symm.trans hmap_r
  linarith

end LinearGaussianDom

/-! ### Part 2: Pisier's Convex Gaussian Comparison (`eq:comparison`) -/

section PisierComparison

/-- Smooth (`C¹`) case of Pisier's Gaussian comparison inequality (`eq:comparison`). -/
private lemma gaussian_pisier_comparison_C1 {m d : ℕ}
    {F : EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin d)}
    {DF : EuclideanSpace ℝ (Fin m) → (EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))}
    {b : ℝ} (hb : 0 ≤ b)
    (hDF_cont : Continuous DF) (hF_deriv : ∀ x, HasFDerivAt F (DF x) x)
    (hDF_bd : ∀ x, ‖DF x‖ ≤ b)
    {Φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hΦ_conv : ConvexOn ℝ Set.univ Φ) (hΦ_cont : Continuous Φ) (hΦ_nn : ∀ x, 0 ≤ Φ x)
    {C α : ℝ} (hC : 0 ≤ C) (hα : 0 ≤ α) (hΦ_bd : ∀ x, Φ x ≤ C * Real.exp (α * ‖x‖)) :
    ∫ z, Φ (F z - ∫ z', F z' ∂stdGauss m) ∂stdGauss m ≤
      ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := by
  have hF_lip : ∀ x y, ‖F x - F y‖ ≤ b * ‖x - y‖ := fun x y => by
    have hconv : Convex ℝ (Set.univ : Set (EuclideanSpace ℝ (Fin m))) := convex_univ
    have hdiff : ∀ z ∈ (Set.univ : Set (EuclideanSpace ℝ (Fin m))), HasFDerivWithinAt F (DF z) Set.univ z :=
      fun z _ => (hF_deriv z).hasFDerivWithinAt
    exact hconv.norm_image_sub_le_of_norm_hasFDerivWithin_le hdiff (fun z _ => hDF_bd z)
      (Set.mem_univ y) (Set.mem_univ x)
  have hF_cont : Continuous F :=
    continuous_iff_continuousAt.mpr fun x => (hF_deriv x).continuousAt
  have hF_int : Integrable F (stdGauss m) := by
    have hdom : Integrable (fun z : EuclideanSpace ℝ (Fin m) => ‖F 0‖ + b * ‖z‖) (stdGauss m) :=
      (integrable_const _).add (((stdGauss_integrable_norm_pow m 1).congr
        (Filter.Eventually.of_forall fun w => by simp)).const_mul b)
    refine Integrable.mono' hdom hF_cont.aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    have h1 := hF_lip z 0
    rw [sub_zero] at h1
    have h2 : ‖F z‖ ≤ ‖F 0‖ + ‖F z - F 0‖ :=
      calc ‖F z‖ = ‖F 0 + (F z - F 0)‖ := by congr 1; abel
        _ ≤ ‖F 0‖ + ‖F z - F 0‖ := norm_add_le _ _
    linarith
  set μF := ∫ z', F z' ∂stdGauss m
  have hΦ_lhs_int : Integrable (fun z => Φ (F z - μF)) (stdGauss m) :=
    stdGauss_integrable_of_exp_linear (hΦ_cont.comp (hF_cont.sub continuous_const)).measurable
      (C := C * Real.exp (α * ‖F 0 - μF‖)) (α := α * b) (by positivity) (mul_nonneg hα hb) fun z => by
        rw [abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
        refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
        have h1 : ‖F z - μF‖ ≤ ‖F 0 - μF‖ + b * ‖z‖ := by
          have : F z - μF = (F 0 - μF) + (F z - F 0) := by abel
          have htri : ‖F z - μF‖ ≤ ‖F 0 - μF‖ + ‖F z - F 0‖ := by rw [this]; exact norm_add_le _ _
          have hlip := hF_lip z 0; rw [sub_zero] at hlip
          linarith
        nlinarith [hα]
  have hΦ_diff_int : Integrable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
      Φ (F p.1 - F p.2)) ((stdGauss m).prod (stdGauss m)) := by
    have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) => Φ (F p.1 - F p.2)) :=
      hΦ_cont.comp ((hF_cont.comp continuous_fst).sub (hF_cont.comp continuous_snd))
    have hdom : Integrable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
        C * Real.exp ((α * b) * ‖p.1‖) * Real.exp ((α * b) * ‖p.2‖))
        ((stdGauss m).prod (stdGauss m)) :=
      ((stdGauss_integrable_exp_mul_norm m (α * b)).const_mul C).mul_prod
        (stdGauss_integrable_exp_mul_norm m (α * b))
    refine Integrable.mono' hdom hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun p => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
    refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
    have h1 : ‖F p.1 - F p.2‖ ≤ b * (‖p.1‖ + ‖p.2‖) :=
      le_trans (hF_lip p.1 p.2) (mul_le_mul_of_nonneg_left (norm_sub_le p.1 p.2) hb)
    nlinarith [hα]
  -- Step 1: Symmetrization via Jensen!
  have hstep1 : ∫ z, Φ (F z - μF) ∂stdGauss m ≤
      ∫ p, Φ (F p.1 - F p.2) ∂((stdGauss m).prod (stdGauss m)) := by
    rw [MeasureTheory.integral_prod _ hΦ_diff_int]
    refine integral_mono hΦ_lhs_int hΦ_diff_int.integral_prod_left fun z => ?_
    have hmean : ∫ z', (F z - F z') ∂stdGauss m = F z - μF := by
      rw [integral_sub (integrable_const _) hF_int, integral_const, probReal_univ, one_smul]
    have hgi : Integrable (Φ ∘ fun z' => F z - F z') (stdGauss m) :=
      stdGauss_integrable_of_exp_linear (hΦ_cont.comp (continuous_const.sub hF_cont)).measurable
        (C := C * Real.exp (α * (b * ‖z‖))) (α := α * b) (by positivity) (mul_nonneg hα hb) fun z' => by
          dsimp only [Function.comp_apply]
          rw [abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
          refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
          have h1 := le_trans (hF_lip z z') (mul_le_mul_of_nonneg_left (norm_sub_le z z') hb)
          nlinarith [hα]
    have hJ := hΦ_conv.map_integral_le hΦ_cont.continuousOn isClosed_univ
      (Filter.Eventually.of_forall fun _ => Set.mem_univ _) ((integrable_const _).sub hF_int) hgi
    dsimp only [Pi.sub_apply] at hJ
    rwa [hmean] at hJ
  -- Step 2: FTC along `γ(θ) = cos θ • z' + sin θ • z` (`θ ∈ [0, π/2]`) + Jensen over `μ_unif`!
  have hpi2 : 0 < Real.pi / 2 := by positivity
  let μ_unif : Measure ℝ := (ENNReal.ofReal (Real.pi / 2))⁻¹ • volume.restrict (Set.Ioc (0 : ℝ) (Real.pi / 2))
  have hprob_unif : IsProbabilityMeasure μ_unif := ⟨by
    dsimp [μ_unif]
    rw [Measure.restrict_apply_univ, Real.volume_Ioc, sub_zero,
      ENNReal.inv_mul_cancel (ENNReal.ofReal_pos.mpr hpi2).ne' ENNReal.ofReal_ne_top]⟩
  let γ : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) → ℝ → EuclideanSpace ℝ (Fin m) :=
    fun p θ => Real.cos θ • p.2 + Real.sin θ • p.1
  let γ' : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) → ℝ → EuclideanSpace ℝ (Fin m) :=
    fun p θ => (-Real.sin θ) • p.2 + Real.cos θ • p.1
  have hγ_deriv : ∀ p θ, HasDerivAt (γ p) (γ' p θ) θ := fun p θ => by
    dsimp [γ, γ']
    exact ((Real.hasDerivAt_cos θ).smul_const p.2).add ((Real.hasDerivAt_sin θ).smul_const p.1)
  have hftc : ∀ p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m),
      F p.1 - F p.2 = ∫ θ, ((Real.pi / 2) • DF (γ p θ) (γ' p θ)) ∂μ_unif := fun p => by
    have hcomp_d : ∀ θ ∈ Set.uIcc (0 : ℝ) (Real.pi / 2),
        HasDerivAt (fun s => F (γ p s)) (DF (γ p θ) (γ' p θ)) θ := fun θ _ =>
      (hF_deriv (γ p θ)).comp_hasDerivAt θ (hγ_deriv p θ)
    have hcont_g : Continuous (fun θ : ℝ => DF (γ p θ) (γ' p θ)) := by
      have hγc : Continuous (γ p) :=
        (Real.continuous_cos.smul continuous_const).add (Real.continuous_sin.smul continuous_const)
      have hγ'c : Continuous (γ' p) :=
        (Real.continuous_sin.neg.smul continuous_const).add (Real.continuous_cos.smul continuous_const)
      exact (hDF_cont.comp hγc).clm_apply hγ'c
    have h1 := intervalIntegral.integral_eq_sub_of_hasDerivAt hcomp_d
      (hcont_g.intervalIntegrable 0 (Real.pi / 2))
    have h0 : γ p 0 = p.2 := by simp [γ]
    have hhalf : γ p (Real.pi / 2) = p.1 := by simp [γ]
    rw [hhalf, h0] at h1
    rw [← h1, intervalIntegral.integral_of_le hpi2.le]
    dsimp [μ_unif]
    rw [integral_smul_measure, ENNReal.toReal_inv, ENNReal.toReal_ofReal hpi2.le,
      integral_smul, smul_smul, inv_mul_cancel₀ hpi2.ne', one_smul]
  -- Joint integrability of `Φ((π/2) • DF(γ p θ) (γ' p θ))` on `(stdGauss m × stdGauss m) × μ_unif`:
  let G : (EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m)) × ℝ → ℝ :=
    fun q => Φ ((Real.pi / 2) • DF (γ q.1 q.2) (γ' q.1 q.2))
  have hG_cont : Continuous G := by
    have hγc : Continuous (fun q : (EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m)) × ℝ => γ q.1 q.2) :=
      ((Real.continuous_cos.comp continuous_snd).smul (continuous_snd.comp continuous_fst)).add
        ((Real.continuous_sin.comp continuous_snd).smul (continuous_fst.comp continuous_fst))
    have hγ'c : Continuous (fun q : (EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m)) × ℝ => γ' q.1 q.2) :=
      (((Real.continuous_sin.comp continuous_snd).neg).smul (continuous_snd.comp continuous_fst)).add
        ((Real.continuous_cos.comp continuous_snd).smul (continuous_fst.comp continuous_fst))
    exact hΦ_cont.comp ((continuous_const_smul (Real.pi / 2)).comp ((hDF_cont.comp hγc).clm_apply hγ'c))
  have hG_int : Integrable G (((stdGauss m).prod (stdGauss m)).prod μ_unif) := by
    have hdom_p : Integrable (fun p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
        C * Real.exp ((α * (Real.pi / 2) * b) * ‖p.1‖) * Real.exp ((α * (Real.pi / 2) * b) * ‖p.2‖))
        ((stdGauss m).prod (stdGauss m)) :=
      ((stdGauss_integrable_exp_mul_norm m (α * (Real.pi / 2) * b)).const_mul C).mul_prod
        (stdGauss_integrable_exp_mul_norm m (α * (Real.pi / 2) * b))
    refine Integrable.mono' (hdom_p.comp_fst μ_unif) hG_cont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun q => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
    refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
    have hnorm1 : ‖(Real.pi / 2) • DF (γ q.1 q.2) (γ' q.1 q.2)‖ ≤ (Real.pi / 2) * b * ‖γ' q.1 q.2‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hpi2]
      calc (Real.pi / 2) * ‖DF (γ q.1 q.2) (γ' q.1 q.2)‖
          ≤ (Real.pi / 2) * (‖DF (γ q.1 q.2)‖ * ‖γ' q.1 q.2‖) :=
            mul_le_mul_of_nonneg_left ((DF _).le_opNorm _) hpi2.le
        _ ≤ (Real.pi / 2) * (b * ‖γ' q.1 q.2‖) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hDF_bd _) (norm_nonneg _)) hpi2.le
        _ = (Real.pi / 2) * b * ‖γ' q.1 q.2‖ := by ring
    have hnorm2 : ‖γ' q.1 q.2‖ ≤ ‖q.1.1‖ + ‖q.1.2‖ := by
      dsimp [γ']
      have htri := norm_add_le ((-Real.sin q.2) • q.1.2) (Real.cos q.2 • q.1.1)
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_neg] at htri
      have hs := Real.abs_sin_le_one q.2
      have hc := Real.abs_cos_le_one q.2
      nlinarith [norm_nonneg q.1.1, norm_nonneg q.1.2]
    have hpb : 0 ≤ (Real.pi / 2) * b := mul_nonneg hpi2.le hb
    have hnorm3 : ‖(Real.pi / 2) • DF (γ q.1 q.2) (γ' q.1 q.2)‖ ≤ (Real.pi / 2) * b * (‖q.1.1‖ + ‖q.1.2‖) :=
      le_trans hnorm1 (mul_le_mul_of_nonneg_left hnorm2 hpb)
    nlinarith [hα, hnorm3]
  have hstep2 : ∫ p, Φ (F p.1 - F p.2) ∂((stdGauss m).prod (stdGauss m)) ≤
      ∫ q, G q ∂(((stdGauss m).prod (stdGauss m)).prod μ_unif) := by
    rw [MeasureTheory.integral_prod G hG_int]
    refine integral_mono hΦ_diff_int hG_int.integral_prod_left fun p => ?_
    rw [hftc p]
    have hcont_v : Continuous (fun θ : ℝ => (Real.pi / 2) • DF (γ p θ) (γ' p θ)) := by
      have hγc : Continuous (γ p) :=
        (Real.continuous_cos.smul continuous_const).add (Real.continuous_sin.smul continuous_const)
      have hγ'c : Continuous (γ' p) :=
        (Real.continuous_sin.neg.smul continuous_const).add (Real.continuous_cos.smul continuous_const)
      exact (continuous_const_smul (Real.pi / 2)).comp ((hDF_cont.comp hγc).clm_apply hγ'c)
    have hfi : Integrable (fun θ : ℝ => (Real.pi / 2) • DF (γ p θ) (γ' p θ)) μ_unif := by
      have h1 : IntegrableOn (fun θ : ℝ => (Real.pi / 2) • DF (γ p θ) (γ' p θ)) (Set.Ioc 0 (Real.pi / 2)) volume :=
        (hcont_v.integrableOn_Icc).mono_set Set.Ioc_subset_Icc_self
      exact h1.smul_measure (ENNReal.inv_ne_top.mpr (ENNReal.ofReal_pos.mpr hpi2).ne')
    have hgi : Integrable (Φ ∘ fun θ : ℝ => (Real.pi / 2) • DF (γ p θ) (γ' p θ)) μ_unif := by
      have h1 : IntegrableOn (Φ ∘ fun θ : ℝ => (Real.pi / 2) • DF (γ p θ) (γ' p θ)) (Set.Ioc 0 (Real.pi / 2)) volume :=
        ((hΦ_cont.comp hcont_v).integrableOn_Icc).mono_set Set.Ioc_subset_Icc_self
      exact h1.smul_measure (ENNReal.inv_ne_top.mpr (ENNReal.ofReal_pos.mpr hpi2).ne')
    exact hΦ_conv.map_integral_le hΦ_cont.continuousOn isClosed_univ
      (Filter.Eventually.of_forall fun _ => Set.mem_univ _) hfi hgi
  -- Step 3: Swap integrals (`∫ θ, ∫ p`) and apply `stdGauss_prod_rot_invariant (-θ)`!
  have hstep3 : ∫ q, G q ∂(((stdGauss m).prod (stdGauss m)).prod μ_unif) ≤
      ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := by
    rw [MeasureTheory.integral_prod_symm G hG_int]
    -- For every `θ`, `(p.1, p.2) ↦ (γ p θ, γ' p θ)` pushes `stdGauss m × stdGauss m` onto `stdGauss m × stdGauss m`!
    have hinner_eq : ∀ θ : ℝ,
        ∫ p, G (p, θ) ∂((stdGauss m).prod (stdGauss m)) =
          ∫ xy, Φ ((Real.pi / 2) • DF xy.1 xy.2) ∂((stdGauss m).prod (stdGauss m)) := fun θ => by
      let ψ : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) →
          EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) := fun p => (γ p θ, γ' p θ)
      have hψ_eq : ψ = rot2 (-θ) ∘ Prod.swap := funext fun p => by
        dsimp [ψ, rot2, γ, γ', Function.comp_apply]
        simp only [Real.cos_neg, Real.sin_neg, neg_smul, sub_neg_eq_add]
      have hψ_meas : Measurable ψ := by
        rw [hψ_eq]
        exact (((continuous_const_smul _).comp continuous_fst).sub ((continuous_const_smul _).comp continuous_snd) |>.prodMk
          (((continuous_const_smul _).comp continuous_fst).add ((continuous_const_smul _).comp continuous_snd))).measurable.comp
          continuous_swap.measurable
      have hψ_law : ((stdGauss m).prod (stdGauss m)).map ψ = (stdGauss m).prod (stdGauss m) := by
        rw [hψ_eq, ← Measure.map_map (by
            exact (((continuous_const_smul _).comp continuous_fst).sub ((continuous_const_smul _).comp continuous_snd) |>.prodMk
              (((continuous_const_smul _).comp continuous_fst).add ((continuous_const_smul _).comp continuous_snd))).measurable)
            continuous_swap.measurable, Measure.prod_swap, stdGauss_prod_rot_invariant (-θ)]
      have hcont_xy : Continuous (fun xy : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
          Φ ((Real.pi / 2) • DF xy.1 xy.2)) :=
        hΦ_cont.comp ((continuous_const_smul (Real.pi / 2)).comp ((hDF_cont.comp continuous_fst).clm_apply continuous_snd))
      have hmap := MeasureTheory.integral_map (μ := (stdGauss m).prod (stdGauss m))
        hψ_meas.aemeasurable hcont_xy.aestronglyMeasurable
        (f := fun xy => Φ ((Real.pi / 2) • DF xy.1 xy.2))
      rw [hψ_law] at hmap
      exact hmap.symm
    simp_rw [hinner_eq]
    rw [integral_const, probReal_univ, one_smul]
    -- Step 4: Condition on `x`, apply `gaussian_linear_convex_dom` to `(π/2) • DF x`!
    have hxy_int : Integrable (fun xy : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
        Φ ((Real.pi / 2) • DF xy.1 xy.2)) ((stdGauss m).prod (stdGauss m)) := by
      have hcont : Continuous (fun xy : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
          Φ ((Real.pi / 2) • DF xy.1 xy.2)) :=
        hΦ_cont.comp ((continuous_const_smul (Real.pi / 2)).comp ((hDF_cont.comp continuous_fst).clm_apply continuous_snd))
      have hdom : Integrable (fun xy : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin m) =>
          C * Real.exp ((α * (Real.pi / 2) * b) * ‖xy.2‖)) ((stdGauss m).prod (stdGauss m)) :=
        ((stdGauss_integrable_exp_mul_norm m (α * (Real.pi / 2) * b)).const_mul C).comp_snd (stdGauss m)
      refine Integrable.mono' hdom hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun xy => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (hΦ_nn _)]
      refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hpi2]
      have h1 := le_trans ((DF xy.1).le_opNorm xy.2) (mul_le_mul_of_nonneg_right (hDF_bd xy.1) (norm_nonneg xy.2))
      have h2 : Real.pi / 2 * ‖(DF xy.1) xy.2‖ ≤ Real.pi / 2 * (b * ‖xy.2‖) :=
        mul_le_mul_of_nonneg_left h1 hpi2.le
      nlinarith [hα, h2]
    rw [MeasureTheory.integral_prod _ hxy_int]
    have hfixed : ∀ x : EuclideanSpace ℝ (Fin m),
        ∫ y, Φ ((Real.pi / 2) • DF x y) ∂stdGauss m ≤ ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := fun x => by
      let A := clmToMat ((Real.pi / 2) • DF x)
      have hA_eq : ∀ y, matApply A y = (Real.pi / 2) • DF x y := fun y => by
        rw [matApply_clmToMat]; rfl
      have hA_op : matOpNorm A ≤ Real.pi / 2 * b := by
        rw [matOpNorm_clmToMat, norm_smul, Real.norm_eq_abs, abs_of_pos hpi2]
        exact mul_le_mul_of_nonneg_left (hDF_bd x) hpi2.le
      have hdom := gaussian_linear_convex_dom (mul_nonneg hpi2.le hb) hA_op hΦ_conv hΦ_cont hΦ_nn hC hα hΦ_bd
      simpa only [hA_eq] using hdom
    calc ∫ x, (∫ y, Φ ((Real.pi / 2) • DF x y) ∂stdGauss m) ∂stdGauss m
        ≤ ∫ _x, (∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d) ∂stdGauss m :=
          integral_mono hxy_int.integral_prod_left (integrable_const _) hfixed
      _ = ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := by rw [integral_const, probReal_univ, one_smul]
  exact le_trans hstep1 (le_trans hstep2 hstep3)

/-- **Pisier's Convex Gaussian Comparison Inequality (`eq:comparison`, `main.tex` lines 1625–1638)**:
for any `b`-Lipschitz map `T : ℝ^m → ℝ^d` (`0 ≤ b`) and any nonnegative continuous convex test `Φ`
with exponential-linear growth `Φ x ≤ C exp(α ‖x‖)`,
`E[Φ(T(Z) - E[T(Z)])] ≤ E[Φ((π / 2) b W)]`. -/
theorem gaussian_pisier_comparison {m d : ℕ}
    {T : EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin d)}
    {b : ℝ} (hb : 0 ≤ b) (hT_lip : ∀ x y, ‖T x - T y‖ ≤ b * ‖x - y‖)
    {Φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hΦ_conv : ConvexOn ℝ Set.univ Φ) (hΦ_cont : Continuous Φ) (hΦ_nn : ∀ x, 0 ≤ Φ x)
    {C α : ℝ} (hC : 0 ≤ C) (hα : 0 ≤ α) (hΦ_bd : ∀ x, Φ x ≤ C * Real.exp (α * ‖x‖)) :
    ∫ z, Φ (T z - ∫ z', T z' ∂stdGauss m) ∂stdGauss m ≤
      ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := by
  have hT_cont : Continuous T := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (b + 1), by positivity, fun y hy => ?_⟩
    rw [dist_eq_norm] at hy ⊢
    calc ‖T y - T x‖ ≤ b * ‖y - x‖ := hT_lip y x
      _ < (b + 1) * (ε / (b + 1)) := by nlinarith [norm_nonneg (y - x)]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hT_int : Integrable T (stdGauss m) := by
    have hdom : Integrable (fun z : EuclideanSpace ℝ (Fin m) => ‖T 0‖ + b * ‖z‖) (stdGauss m) :=
      (integrable_const _).add (((stdGauss_integrable_norm_pow m 1).congr
        (Filter.Eventually.of_forall fun w => by simp)).const_mul b)
    refine Integrable.mono' hdom hT_cont.aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    have h1 := hT_lip z 0; rw [sub_zero] at h1
    have h2 : ‖T z‖ ≤ ‖T 0‖ + ‖T z - T 0‖ :=
      calc ‖T z‖ = ‖T 0 + (T z - T 0)‖ := by congr 1; abel
        _ ≤ ‖T 0‖ + ‖T z - T 0‖ := norm_add_le _ _
    linarith
  -- Smooth `T` via `T_k x = ∫ u, T (x + δ_k • u) ∂stdGauss m` with `δ_k = (k + 1)⁻¹`:
  let δ : ℕ → ℝ := fun k => ((k : ℝ) + 1)⁻¹
  have hδ_pos : ∀ k, 0 < δ k := fun k => by dsimp [δ]; positivity
  have hδ_le1 : ∀ k, δ k ≤ 1 := fun k => by
    dsimp [δ]; rw [inv_le_one₀ (by positivity)]; linarith [Nat.cast_nonneg (α := ℝ) k]
  let Tk : ℕ → EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin d) :=
    fun k x => ∫ u, T (x + δ k • u) ∂stdGauss m
  have hT_shift_int : ∀ (k : ℕ) (x : EuclideanSpace ℝ (Fin m)),
      Integrable (fun u => T (x + δ k • u)) (stdGauss m) := fun k x => by
    have hdom : Integrable (fun u : EuclideanSpace ℝ (Fin m) => ‖T x‖ + b * δ k * ‖u‖) (stdGauss m) :=
      (integrable_const _).add (((stdGauss_integrable_norm_pow m 1).congr
        (Filter.Eventually.of_forall fun w => by simp)).const_mul _)
    refine Integrable.mono' hdom
      (hT_cont.comp (continuous_const.add (continuous_const_smul (δ k)))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => ?_)
    have h1 := hT_lip (x + δ k • u) x
    rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos (hδ_pos k)] at h1
    have h2 : ‖T (x + δ k • u)‖ ≤ ‖T x‖ + ‖T (x + δ k • u) - T x‖ :=
      calc ‖T (x + δ k • u)‖ = ‖T x + (T (x + δ k • u) - T x)‖ := by congr 1; abel
        _ ≤ ‖T x‖ + ‖T (x + δ k • u) - T x‖ := norm_add_le _ _
    nlinarith
  have hTk_lip : ∀ k x y, ‖Tk k x - Tk k y‖ ≤ b * ‖x - y‖ := fun k x y => by
    dsimp [Tk]
    rw [← integral_sub (hT_shift_int k x) (hT_shift_int k y)]
    calc ‖∫ u, (T (x + δ k • u) - T (y + δ k • u)) ∂stdGauss m‖
        ≤ ∫ u, ‖T (x + δ k • u) - T (y + δ k • u)‖ ∂stdGauss m := norm_integral_le_integral_norm _
      _ ≤ ∫ _u, (b * ‖x - y‖) ∂stdGauss m :=
          integral_mono ((hT_shift_int k x).sub (hT_shift_int k y)).norm (integrable_const _) fun u => by
            have := hT_lip (x + δ k • u) (y + δ k • u)
            rwa [add_sub_add_right_eq_sub] at this
      _ = b * ‖x - y‖ := by rw [integral_const, probReal_univ, one_smul]
  have hTk_unif : ∀ k x, ‖Tk k x - T x‖ ≤ δ k * b * Real.sqrt (m : ℝ) := fun k x => by
    dsimp [Tk]
    have hconst : T x = ∫ _u, T x ∂stdGauss m := by rw [integral_const, probReal_univ, one_smul]
    conv_lhs => rw [hconst, ← integral_sub (hT_shift_int k x) (integrable_const _)]
    have hnorm_u : ∫ u : EuclideanSpace ℝ (Fin m), ‖u‖ ∂stdGauss m ≤ Real.sqrt (m : ℝ) := by
      have hj := sq_integral_le_integral_sq (P := stdGauss m) (f := fun u : EuclideanSpace ℝ (Fin m) => ‖u‖)
        ((stdGauss_integrable_norm_pow m 1).congr (Filter.Eventually.of_forall fun w => by simp))
        (stdGauss_integrable_norm_pow m 2)
      rw [stdGauss_integral_norm_sq m] at hj
      have h := Real.sqrt_le_sqrt hj
      rwa [Real.sqrt_sq (integral_nonneg fun _ => norm_nonneg _)] at h
    calc ‖∫ u, (T (x + δ k • u) - T x) ∂stdGauss m‖
        ≤ ∫ u, ‖T (x + δ k • u) - T x‖ ∂stdGauss m := norm_integral_le_integral_norm _
      _ ≤ ∫ u, (δ k * b) * ‖u‖ ∂stdGauss m :=
          integral_mono ((hT_shift_int k x).sub (integrable_const _)).norm
            (((stdGauss_integrable_norm_pow m 1).congr (Filter.Eventually.of_forall fun w => by simp)).const_mul _)
            fun u => by
              have := hT_lip (x + δ k • u) x
              rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos (hδ_pos k)] at this
              linarith
      _ = (δ k * b) * ∫ u, ‖u‖ ∂stdGauss m := integral_const_mul _ _
      _ ≤ (δ k * b) * Real.sqrt (m : ℝ) := mul_le_mul_of_nonneg_left hnorm_u (mul_nonneg (hδ_pos k).le hb)
      _ = δ k * b * Real.sqrt (m : ℝ) := by ring
  -- Each `Tk k` is `C¹` with `‖DF_k x‖ ≤ b`, so `gaussian_pisier_comparison_C1` applies!
  have hTk_bound : ∀ k : ℕ,
      ∫ z, Φ (Tk k z - ∫ z', Tk k z' ∂stdGauss m) ∂stdGauss m ≤
        ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d := fun k => by
    let φ : Fin d → EuclideanSpace ℝ (Fin m) → ℝ := fun i u => (T (δ k • u)) i
    have hφ_pg : ∀ i : Fin d, HasPolyGrowth (φ i) := fun i =>
      hasPolyGrowth_of_lipschitz (K := b * δ k) (mul_nonneg hb (hδ_pos k).le) fun u₁ u₂ => by
        dsimp [φ]
        calc |(T (δ k • u₁)) i - (T (δ k • u₂)) i|
            ≤ ‖T (δ k • u₁) - T (δ k • u₂)‖ := by
              have h1 := PiLp.norm_apply_le (T (δ k • u₁) - T (δ k • u₂)) i
              simpa [Real.norm_eq_abs] using h1
          _ ≤ b * ‖δ k • u₁ - δ k • u₂‖ := hT_lip _ _
          _ = b * δ k * ‖u₁ - u₂‖ := by
              rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (hδ_pos k)]; ring
    have hTk_coord : ∀ (i : Fin d) (x : EuclideanSpace ℝ (Fin m)),
        (Tk k x) i = gaussSmooth (φ i) ((δ k)⁻¹ • x) := fun i x => by
      dsimp [Tk, gaussSmooth, φ]
      have hcomm := (EuclideanSpace.proj i).integral_comp_comm (hT_shift_int k x)
      change (∫ u, (T (x + δ k • u)) i ∂stdGauss m) = (∫ u, T (x + δ k • u) ∂stdGauss m) i at hcomm
      rw [← hcomm]
      refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
      dsimp only
      rw [smul_add, smul_smul, mul_inv_cancel₀ (hδ_pos k).ne', one_smul]
    let DFk : EuclideanSpace ℝ (Fin m) → (EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d)) :=
      fun x => matCLM (Matrix.of fun i j => (δ k)⁻¹ * (gaussGrad (φ i) ((δ k)⁻¹ • x)) j)
    have hDFk_cont : Continuous DFk := by
      have hcoeff_cont : ∀ (i : Fin d) (j : Fin m),
          Continuous (fun x : EuclideanSpace ℝ (Fin m) => (δ k)⁻¹ * (gaussGrad (φ i) ((δ k)⁻¹ • x)) j) := fun i j => by
        refine continuous_const.mul ?_
        have h1 : (fun x : EuclideanSpace ℝ (Fin m) => (gaussGrad (φ i) ((δ k)⁻¹ • x)) j) =
            fun x => inner ℝ (gaussGrad (φ i) ((δ k)⁻¹ • x)) (EuclideanSpace.single j (1 : ℝ)) :=
          funext fun x => by simp [EuclideanSpace.inner_single_right]
        rw [h1]
        have hdiff_g : Continuous (fun y : EuclideanSpace ℝ (Fin m) =>
            inner ℝ (gaussGrad (φ i) y) (EuclideanSpace.single j (1 : ℝ))) :=
          continuous_iff_continuousAt.mpr fun y =>
            (hasFDerivAt_gaussGrad_inner (hφ_pg i) y (EuclideanSpace.single j 1)).continuousAt
        exact hdiff_g.comp (continuous_const_smul (δ k)⁻¹)
      have hDFk_sum : DFk = fun x =>
          ∑ i : Fin d, ∑ j : Fin m,
            ((δ k)⁻¹ * (gaussGrad (φ i) ((δ k)⁻¹ • x)) j) •
              ((EuclideanSpace.proj j).smulRight (EuclideanSpace.single i (1 : ℝ))) := by
        funext x
        refine ContinuousLinearMap.ext fun v => ?_
        ext i
        simp [DFk, matCLM_apply, matApply_apply, EuclideanSpace.single, Pi.single_apply,
          Finset.sum_apply, mul_comm]
      rw [hDFk_sum]
      exact continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun j _ =>
        (hcoeff_cont i j).smul continuous_const
    have hTk_deriv : ∀ x, HasFDerivAt (Tk k) (DFk x) x := fun x => by
      have hcoord_d : ∀ i : Fin d, HasFDerivAt (fun z => (Tk k z) i)
          ((EuclideanSpace.proj i).comp (DFk x)) x := fun i => by
        rw [show (fun z => (Tk k z) i) = fun z => gaussSmooth (φ i) ((δ k)⁻¹ • z) from funext (hTk_coord i)]
        have h1 := (hasFDerivAt_gaussSmooth (hφ_pg i) ((δ k)⁻¹ • x)).comp x
          ((hasFDerivAt_id x).const_smul (δ k)⁻¹)
        refine h1.congr_fderiv ?_
        ext v
        simp only [ContinuousLinearMap.comp_apply, innerSL_apply_apply,
          DFk, matCLM_apply, PiLp.inner_apply, RCLike.inner_apply, conj_trivial]
        change ∑ j : Fin m, ((δ k)⁻¹ • v).ofLp j * (gaussGrad (φ i) ((δ k)⁻¹ • x)).ofLp j =
          (matApply (Matrix.of fun i j => (δ k)⁻¹ * (gaussGrad (φ i) ((δ k)⁻¹ • x)).ofLp j) v).ofLp i
        rw [matApply_apply]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [Matrix.of_apply, PiLp.smul_apply, smul_eq_mul]
        ring
      have hpi := hasFDerivAt_pi.mpr hcoord_d
      have hcomp := (EuclideanSpace.equiv (Fin d) ℝ).symm.toContinuousLinearEquiv.hasFDerivAt.comp x hpi
      refine hcomp.congr_fderiv ?_
      refine ContinuousLinearMap.ext fun v => ?_
      ext i
      rfl
    have hDFk_bd : ∀ x, ‖DFk x‖ ≤ b := fun x => by
      refine ContinuousLinearMap.opNorm_le_bound _ hb fun v => ?_
      have hdir : HasDerivAt (fun s : ℝ => Tk k (x + s • v)) (DFk x v) 0 := by
        have hl : HasDerivAt (fun s : ℝ => x + s • v) v 0 := by
          simpa [one_smul] using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x
        have hF : HasFDerivAt (Tk k) (DFk x) (x + (0 : ℝ) • v) := by simpa using hTk_deriv x
        exact hF.comp_hasDerivAt 0 hl
      have htend : Tendsto (fun s : ℝ => ‖s⁻¹ • (Tk k (x + s • v) - Tk k x)‖)
          (nhdsWithin 0 (Set.Ioi 0)) (nhds ‖DFk x v‖) := by
        have h1 := (hasDerivAt_iff_tendsto_slope.mp hdir).mono_left
          (nhdsWithin_mono 0 (fun s (hs : s ∈ Set.Ioi (0 : ℝ)) => ne_of_gt hs))
        simpa [slope_def_module, zero_smul, add_zero] using h1.norm
      refine le_of_tendsto htend (eventually_nhdsWithin_of_forall fun s (hs : 0 < s) => ?_)
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hs)]
      have hlip := hTk_lip k (x + s • v) x
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hs] at hlip
      have hmul := mul_le_mul_of_nonneg_left hlip (inv_pos.mpr hs).le
      calc s⁻¹ * ‖Tk k (x + s • v) - Tk k x‖ ≤ s⁻¹ * (b * (s * ‖v‖)) := hmul
        _ = b * ‖v‖ := by field_simp [hs.ne']
    exact gaussian_pisier_comparison_C1 hb hDFk_cont hTk_deriv hDFk_bd hΦ_conv hΦ_cont hΦ_nn hC hα hΦ_bd
  -- Pass `k → ∞` via dominated convergence!
  set μT := ∫ z', T z' ∂stdGauss m
  have hTk_int : ∀ k, Integrable (Tk k) (stdGauss m) := fun k => by
    have hdom : Integrable (fun z => ‖T z‖ + δ k * b * Real.sqrt (m : ℝ)) (stdGauss m) :=
      hT_int.norm.add (integrable_const _)
    have hcont : Continuous (Tk k) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / (b + 1), by positivity, fun y hy => ?_⟩
      rw [dist_eq_norm] at hy ⊢
      calc ‖Tk k y - Tk k x‖ ≤ b * ‖y - x‖ := hTk_lip k y x
        _ < (b + 1) * (ε / (b + 1)) := by nlinarith [norm_nonneg (y - x)]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    refine Integrable.mono' hdom hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    have h1 := hTk_unif k z
    have h2 : ‖Tk k z‖ ≤ ‖T z‖ + ‖Tk k z - T z‖ :=
      calc ‖Tk k z‖ = ‖T z + (Tk k z - T z)‖ := by congr 1; abel
        _ ≤ ‖T z‖ + ‖Tk k z - T z‖ := norm_add_le _ _
    linarith
  have hmean_diff : ∀ k, ‖(∫ z', Tk k z' ∂stdGauss m) - μT‖ ≤ δ k * b * Real.sqrt (m : ℝ) := fun k => by
    dsimp [μT]; rw [← integral_sub (hTk_int k) hT_int]
    calc ‖∫ z', (Tk k z' - T z') ∂stdGauss m‖
        ≤ ∫ z', ‖Tk k z' - T z'‖ ∂stdGauss m := norm_integral_le_integral_norm _
      _ ≤ ∫ _z', (δ k * b * Real.sqrt (m : ℝ)) ∂stdGauss m :=
          integral_mono ((hTk_int k).sub hT_int).norm (integrable_const _) (hTk_unif k)
      _ = δ k * b * Real.sqrt (m : ℝ) := by rw [integral_const, probReal_univ, one_smul]
  have hpt_diff : ∀ k z, ‖(Tk k z - ∫ z', Tk k z' ∂stdGauss m) - (T z - μT)‖ ≤
      2 * δ k * b * Real.sqrt (m : ℝ) := fun k z => by
    have hsp : (Tk k z - ∫ z', Tk k z' ∂stdGauss m) - (T z - μT) =
        (Tk k z - T z) - ((∫ z', Tk k z' ∂stdGauss m) - μT) := by abel
    rw [hsp]
    linarith only [norm_sub_le (Tk k z - T z) ((∫ z', Tk k z' ∂stdGauss m) - μT), hTk_unif k z, hmean_diff k]
  let R0 : ℝ := ‖T 0 - μT‖ + 2 * b * Real.sqrt (m : ℝ)
  have hdom_dct : Integrable (fun z : EuclideanSpace ℝ (Fin m) =>
      (C * Real.exp (α * R0)) * Real.exp ((α * b) * ‖z‖)) (stdGauss m) :=
    (stdGauss_integrable_exp_mul_norm m (α * b)).const_mul _
  have hlim : Tendsto (fun k => ∫ z, Φ (Tk k z - ∫ z', Tk k z' ∂stdGauss m) ∂stdGauss m) atTop
      (nhds (∫ z, Φ (T z - μT) ∂stdGauss m)) := by
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss m)
      (fun z => (C * Real.exp (α * R0)) * Real.exp ((α * b) * ‖z‖))
      (fun k => by
        have hcont : Continuous (Tk k) := by
          rw [Metric.continuous_iff]; intro x ε hε
          refine ⟨ε / (b + 1), by positivity, fun y hy => ?_⟩
          rw [dist_eq_norm] at hy ⊢
          calc ‖Tk k y - Tk k x‖ ≤ b * ‖y - x‖ := hTk_lip k y x
            _ < (b + 1) * (ε / (b + 1)) := by nlinarith [norm_nonneg (y - x)]
            _ = ε := mul_div_cancel₀ ε (by positivity)
        exact (hΦ_cont.comp (hcont.sub continuous_const)).aestronglyMeasurable)
      hdom_dct
      (fun k => Filter.Eventually.of_forall fun z => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hΦ_nn _), mul_assoc, ← Real.exp_add]
        refine le_trans (hΦ_bd _) (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hC)
        have h1 : ‖Tk k z - ∫ z', Tk k z' ∂stdGauss m‖ ≤ ‖T z - μT‖ + 2 * δ k * b * Real.sqrt (m : ℝ) := by
          have : Tk k z - ∫ z', Tk k z' ∂stdGauss m =
              (T z - μT) + ((Tk k z - ∫ z', Tk k z' ∂stdGauss m) - (T z - μT)) := by abel
          have htri := norm_add_le (T z - μT) ((Tk k z - ∫ z', Tk k z' ∂stdGauss m) - (T z - μT))
          rw [← this] at htri; linarith [hpt_diff k z]
        have h2 : ‖T z - μT‖ ≤ ‖T 0 - μT‖ + b * ‖z‖ := by
          have : T z - μT = (T 0 - μT) + (T z - T 0) := by abel
          have htri := norm_add_le (T 0 - μT) (T z - T 0)
          rw [← this] at htri
          have hlip := hT_lip z 0; rw [sub_zero] at hlip; linarith
        have h3 : 2 * δ k * b * Real.sqrt (m : ℝ) ≤ 2 * b * Real.sqrt (m : ℝ) := by
          have hnn : 0 ≤ 2 * b * Real.sqrt (m : ℝ) := by positivity
          have := mul_le_mul_of_nonneg_right (hδ_le1 k) hnn
          linarith
        dsimp [R0]; nlinarith [hα])
      (Filter.Eventually.of_forall fun z => by
        have harg : Tendsto (fun k => Tk k z - ∫ z', Tk k z' ∂stdGauss m) atTop (nhds (T z - μT)) := by
          refine tendsto_iff_norm_sub_tendsto_zero.mpr
            (squeeze_zero (fun _ => norm_nonneg _) (fun k => hpt_diff k z) ?_)
          have hδ0 : Tendsto δ atTop (nhds 0) := by
            dsimp [δ]
            exact tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
          have hrew : (fun k => 2 * δ k * b * Real.sqrt (m : ℝ)) = fun k => (2 * b * Real.sqrt (m : ℝ)) * δ k :=
            funext fun k => by ring
          rw [hrew]
          simpa using hδ0.const_mul (2 * b * Real.sqrt (m : ℝ))
        exact (hΦ_cont.tendsto _).comp harg)
  exact le_of_tendsto hlim (Filter.Eventually.of_forall hTk_bound)

end PisierComparison

/-! ### Part 3: Scalar MGF, Sub-Gaussian Tail, and Support-Functional Tail -/

section PisierCorollaries

/-- Scalar Pisier MGF bound: for any `b`-Lipschitz `F : ℝ^m → ℝ` (`0 ≤ b`) and `s : ℝ`,
`E[exp(s (F(Z) - E[F(Z)]))] ≤ exp((π² / 8) b² s²)`. -/
theorem gaussian_pisier_scalar_mgf {m : ℕ}
    {F : EuclideanSpace ℝ (Fin m) → ℝ} {b : ℝ} (hb : 0 ≤ b)
    (hF_lip : ∀ x y, |F x - F y| ≤ b * ‖x - y‖) (s : ℝ) :
    ∫ z, Real.exp (s * (F z - ∫ z', F z' ∂stdGauss m)) ∂stdGauss m ≤
      Real.exp ((Real.pi ^ 2 / 8) * b ^ 2 * s ^ 2) := by
  let e0 : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 (1 : ℝ)
  have he0_norm : ‖e0‖ = 1 := by
    have hsq : ‖e0‖ ^ 2 = 1 := by
      rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_one]; simp [e0, EuclideanSpace.single]
    have h := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] at h
  let T : EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin 1) := fun z => F z • e0
  have hT_lip : ∀ x y, ‖T x - T y‖ ≤ b * ‖x - y‖ := fun x y => by
    dsimp [T]; rw [← sub_smul, norm_smul, Real.norm_eq_abs, he0_norm, mul_one]; exact hF_lip x y
  let Φ : EuclideanSpace ℝ (Fin 1) → ℝ := fun v => Real.exp (s * v 0)
  have hΦ_conv : ConvexOn ℝ Set.univ Φ := by
    refine ⟨convex_univ, fun x _ y _ a b' ha hb' hab => ?_⟩
    change Real.exp (s * (a * x.ofLp 0 + b' * y.ofLp 0)) ≤
      a * Real.exp (s * x.ofLp 0) + b' * Real.exp (s * y.ofLp 0)
    have hlin : s * (a * x.ofLp 0 + b' * y.ofLp 0) = a * (s * x.ofLp 0) + b' * (s * y.ofLp 0) := by ring
    rw [hlin]
    exact convexOn_exp.2 (Set.mem_univ _) (Set.mem_univ _) ha hb' hab
  have hΦ_cont : Continuous Φ :=
    Real.continuous_exp.comp (continuous_const.mul (EuclideanSpace.proj 0).continuous)
  have hΦ_nn : ∀ v, 0 ≤ Φ v := fun _ => (Real.exp_pos _).le
  have hΦ_bd : ∀ v, Φ v ≤ 1 * Real.exp (|s| * ‖v‖) := fun v => by
    rw [one_mul]; dsimp [Φ]; refine Real.exp_le_exp.mpr ?_
    have hv0 : |v 0| ≤ ‖v‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le v 0
    calc s * v 0 ≤ |s * v 0| := le_abs_self _
      _ = |s| * |v 0| := abs_mul s (v 0)
      _ ≤ |s| * ‖v‖ := mul_le_mul_of_nonneg_left hv0 (abs_nonneg s)
  have hcomp := gaussian_pisier_comparison (T := T) hb hT_lip hΦ_conv hΦ_cont hΦ_nn
    zero_le_one (abs_nonneg s) hΦ_bd
  have hT_mean : ∫ z', T z' ∂stdGauss m = (∫ z', F z' ∂stdGauss m) • e0 := by
    dsimp [T]; exact integral_smul_const _ _
  have hL : ∀ z, Φ (T z - ∫ z', T z' ∂stdGauss m) = Real.exp (s * (F z - ∫ z', F z' ∂stdGauss m)) := fun z => by
    rw [hT_mean]; dsimp [Φ, T]; simp [e0, EuclideanSpace.single]
  have hR : ∫ w : EuclideanSpace ℝ (Fin 1), Φ ((Real.pi / 2 * b) • w) ∂stdGauss 1 =
      Real.exp ((Real.pi ^ 2 / 8) * b ^ 2 * s ^ 2) := by
    have hrew : (fun w : EuclideanSpace ℝ (Fin 1) => Φ ((Real.pi / 2 * b) • w)) =
        fun w => Real.exp (inner ℝ ((s * (Real.pi / 2 * b)) • e0) w) := funext fun w => by
      dsimp [Φ]; congr 1
      rw [real_inner_smul_left, EuclideanSpace.inner_single_left]
      simp; ring
    rw [hrew, stdGauss_integral_exp_inner, norm_smul, Real.norm_eq_abs, he0_norm, mul_one,
      sq_abs]
    congr 1; ring
  simp_rw [hL] at hcomp
  rwa [hR] at hcomp

/-- Symmetric support function `hAbs S₀ x = sup_{v ∈ S₀ ∪ (-S₀)} ⟨x, v⟩ = sup_{v ∈ S₀} |⟨x, v⟩|`. -/
noncomputable def symmSuppFunc {d : ℕ} (S₀ : Set (EuclideanSpace ℝ (Fin d)))
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  suppFunc (S₀ ∪ (fun v => -v) '' S₀) x

lemma symmSuppFunc_eq_max {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (hS₀_ne : S₀.Nonempty) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K) (x : EuclideanSpace ℝ (Fin d)) :
    symmSuppFunc S₀ x = max (suppFunc S₀ x) (suppFunc S₀ (-x)) := by
  have hbd_S : ∀ z : EuclideanSpace ℝ (Fin d), BddAbove ((fun v => inner ℝ z v) '' S₀) := fun z =>
    ⟨‖z‖ * K, by
      rintro _ ⟨v, hv, rfl⟩
      exact le_trans (real_inner_le_norm z v) (mul_le_mul_of_nonneg_left (hS₀_bd v hv) (norm_nonneg z))⟩
  have hneg_im : (fun v => inner ℝ x v) '' ((fun v => -v) '' S₀) =
      (fun v => inner ℝ (-x) v) '' S₀ := by
    ext r; simp only [Set.mem_image]; constructor
    · rintro ⟨_, ⟨v, hv, rfl⟩, rfl⟩; exact ⟨v, hv, by rw [inner_neg_left, inner_neg_right]⟩
    · rintro ⟨v, hv, rfl⟩; exact ⟨-v, ⟨v, hv, rfl⟩, by rw [inner_neg_left, inner_neg_right]⟩
  unfold symmSuppFunc suppFunc
  rw [Set.image_union, hneg_im, csSup_union (hbd_S x) (hS₀_ne.image _) (hbd_S (-x)) (hS₀_ne.image _)]

lemma abs_inner_le_symmSuppFunc {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K) {v : EuclideanSpace ℝ (Fin d)} (hv : v ∈ S₀)
    (x : EuclideanSpace ℝ (Fin d)) :
    |inner ℝ v x| ≤ symmSuppFunc S₀ x := by
  have hbd : BddAbove ((fun u => inner ℝ x u) '' (S₀ ∪ (fun u => -u) '' S₀)) :=
    ⟨‖x‖ * K, by
      rintro _ ⟨u, hu | ⟨w, hw, rfl⟩, rfl⟩
      · exact le_trans (real_inner_le_norm x u) (mul_le_mul_of_nonneg_left (hS₀_bd u hu) (norm_nonneg x))
      · dsimp only
        rw [inner_neg_right]
        calc -inner ℝ x w ≤ |inner ℝ x w| := neg_le_abs _
          _ ≤ ‖x‖ * ‖w‖ := abs_real_inner_le_norm x w
          _ ≤ ‖x‖ * K := mul_le_mul_of_nonneg_left (hS₀_bd w hw) (norm_nonneg x)⟩
  unfold symmSuppFunc suppFunc
  rw [abs_le]
  refine ⟨?_, ?_⟩
  · have h1 : inner ℝ x (-v) ≤ sSup ((fun u => inner ℝ x u) '' (S₀ ∪ (fun u => -u) '' S₀)) :=
      le_csSup hbd ⟨-v, Or.inr ⟨v, hv, rfl⟩, rfl⟩
    rw [inner_neg_right, real_inner_comm] at h1; linarith
  · have h1 : inner ℝ x v ≤ sSup ((fun u => inner ℝ x u) '' (S₀ ∪ (fun u => -u) '' S₀)) :=
      le_csSup hbd ⟨v, Or.inl hv, rfl⟩
    rwa [real_inner_comm] at h1

lemma symmSuppFunc_nonneg {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K)
    (x : EuclideanSpace ℝ (Fin d)) :
    0 ≤ symmSuppFunc S₀ x := by
  have := abs_inner_le_symmSuppFunc hS₀_bd h0 x
  simpa using this

lemma symmSuppFunc_lipschitz {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (hS₀_ne : S₀.Nonempty) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K)
    (x y : EuclideanSpace ℝ (Fin d)) :
    |symmSuppFunc S₀ x - symmSuppFunc S₀ y| ≤ K * ‖x - y‖ :=
  suppFunc_lipschitz (hS₀_ne.mono Set.subset_union_left)
    (fun v hv => by rcases hv with hv | ⟨w, hw, rfl⟩; exact hS₀_bd v hv; rw [norm_neg]; exact hS₀_bd w hw)
    x y

lemma symmSuppFunc_convexOn {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (hS₀_ne : S₀.Nonempty) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K) :
    ConvexOn ℝ Set.univ (symmSuppFunc S₀) :=
  suppFunc_convexOn (hS₀_ne.mono Set.subset_union_left)
    (fun v hv => by rcases hv with hv | ⟨w, hw, rfl⟩; exact hS₀_bd v hv; rw [norm_neg]; exact hS₀_bd w hw)

lemma integral_symmSuppFunc_le_two_gaussWidth {d : ℕ} {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ}
    (h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K) :
    0 ≤ gaussWidth S₀ ∧ ∫ w, symmSuppFunc S₀ w ∂stdGauss d ≤ 2 * gaussWidth S₀ := by
  have hS₀_ne : S₀.Nonempty := ⟨0, h0⟩
  have hK : 0 ≤ K := le_trans (norm_nonneg 0) (hS₀_bd 0 h0)
  have hbd_S : ∀ z : EuclideanSpace ℝ (Fin d), BddAbove ((fun v => inner ℝ z v) '' S₀) := fun z =>
    ⟨‖z‖ * K, by
      rintro _ ⟨v, hv, rfl⟩
      exact le_trans (real_inner_le_norm z v) (mul_le_mul_of_nonneg_left (hS₀_bd v hv) (norm_nonneg z))⟩
  have hsupp_nn : ∀ w, 0 ≤ suppFunc S₀ w := fun w => by
    unfold suppFunc; simpa using le_csSup (hbd_S w) ⟨0, h0, rfl⟩
  have hsupp_cont : Continuous (suppFunc S₀) := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hy
    calc |suppFunc S₀ y - suppFunc S₀ x| ≤ K * ‖y - x‖ := suppFunc_lipschitz hS₀_ne hS₀_bd y x
      _ < (K + 1) * (ε / (K + 1)) := by nlinarith [norm_nonneg (y - x)]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hsupp_int : Integrable (suppFunc S₀) (stdGauss d) := by
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' (hn1.const_mul K) hsupp_cont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hsupp_nn w)]
    have h1 := suppFunc_lipschitz hS₀_ne hS₀_bd w 0
    have h00 : suppFunc S₀ 0 = 0 := by unfold suppFunc; simp [hS₀_ne]
    rw [h00, sub_zero, sub_zero, abs_of_nonneg (hsupp_nn w)] at h1; exact h1
  have hsymm_cont : Continuous (symmSuppFunc S₀) := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hy
    calc |symmSuppFunc S₀ y - symmSuppFunc S₀ x| ≤ K * ‖y - x‖ := symmSuppFunc_lipschitz hS₀_ne hS₀_bd y x
      _ < (K + 1) * (ε / (K + 1)) := by nlinarith [norm_nonneg (y - x)]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
  have hsupp_neg_int : Integrable (fun w => suppFunc S₀ (-w)) (stdGauss d) := by
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' (hn1.const_mul K) (hsupp_cont.comp continuous_neg).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hsupp_nn (-w))]
    have h1 := suppFunc_lipschitz hS₀_ne hS₀_bd (-w) 0
    have h00 : suppFunc S₀ 0 = 0 := by unfold suppFunc; simp [hS₀_ne]
    rw [h00, sub_zero, sub_zero, norm_neg, abs_of_nonneg (hsupp_nn (-w))] at h1; exact h1
  have hsymm_int : Integrable (symmSuppFunc S₀) (stdGauss d) :=
    Integrable.mono' (hsupp_int.add hsupp_neg_int) hsymm_cont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        dsimp only [Pi.add_apply]
        rw [Real.norm_eq_abs, abs_of_nonneg (symmSuppFunc_nonneg h0 hS₀_bd w), symmSuppFunc_eq_max hS₀_ne hS₀_bd w]
        exact max_le (by linarith [hsupp_nn (-w)]) (by linarith [hsupp_nn w]))
  have hneg_eq : ∫ w, suppFunc S₀ (-w) ∂stdGauss d = gaussWidth S₀ := by
    have hmap := MeasureTheory.integral_map (μ := stdGauss d) eNeg.continuous.measurable.aemeasurable
      (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact hsupp_cont.aestronglyMeasurable) (f := suppFunc S₀)
    rw [stdGauss_map_linearIsometryEquiv eNeg] at hmap
    exact hmap.symm
  refine ⟨integral_nonneg hsupp_nn, ?_⟩
  calc ∫ w, symmSuppFunc S₀ w ∂stdGauss d
      ≤ ∫ w, (suppFunc S₀ w + suppFunc S₀ (-w)) ∂stdGauss d :=
        integral_mono hsymm_int (hsupp_int.add hsupp_neg_int) fun w => by
          rw [symmSuppFunc_eq_max hS₀_ne hS₀_bd w]
          exact max_le (by linarith [hsupp_nn (-w)]) (by linarith [hsupp_nn w])
    _ = gaussWidth S₀ + gaussWidth S₀ := by
        rw [integral_add hsupp_int hsupp_neg_int, hneg_eq]; rfl
    _ = 2 * gaussWidth S₀ := by ring

/-- **Vector support-functional tail bound (`main.tex` lines 1640–1647)**:
for any `b`-Lipschitz `T : ℝ^m → ℝ^d` (`0 < b`), any nonempty bounded `S₀ ∋ 0` with radius `K > 0`,
and any `u ≥ 0`:
`P(symmSuppFunc S₀ (T Z - E[T Z]) ≥ 4 b w(S₀) + u) ≤ exp(-u² / (32 b² K²))`.
In particular, with `u = 6 b K L`, the probability is `≤ exp(-L²)`. -/
theorem gaussian_pisier_vector_supp_tail {m d : ℕ}
    {T : EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin d)}
    {b K : ℝ} (hb : 0 < b) (hK : 0 < K)
    (hT_lip : ∀ x y, ‖T x - T y‖ ≤ b * ‖x - y‖)
    {S₀ : Set (EuclideanSpace ℝ (Fin d))}
    (h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K)
    {u : ℝ} (hu : 0 ≤ u) :
    (stdGauss m {z | 4 * b * gaussWidth S₀ + u ≤
        symmSuppFunc S₀ (T z - ∫ z', T z' ∂stdGauss m)}).toReal ≤
      Real.exp (-u ^ 2 / (32 * b ^ 2 * K ^ 2)) := by
  have hS₀_ne : S₀.Nonempty := ⟨0, h0⟩
  have ⟨hw_nn, hE_symm⟩ := integral_symmSuppFunc_le_two_gaussWidth h0 hS₀_bd
  have hpi4 : Real.pi ≤ 4 := Real.pi_le_four
  have hpi0 : 0 < Real.pi := Real.pi_pos
  have hT_cont : Continuous T := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (b + 1), by positivity, fun y hy => ?_⟩
    rw [dist_eq_norm] at hy ⊢
    calc ‖T y - T x‖ ≤ b * ‖y - x‖ := hT_lip y x
      _ < (b + 1) * (ε / (b + 1)) := by nlinarith [norm_nonneg (y - x)]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hsymm_cont : Continuous (symmSuppFunc S₀) := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hy
    calc |symmSuppFunc S₀ y - symmSuppFunc S₀ x| ≤ K * ‖y - x‖ := symmSuppFunc_lipschitz hS₀_ne hS₀_bd y x
      _ < (K + 1) * (ε / (K + 1)) := by nlinarith [norm_nonneg (y - x)]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  -- For any `s ≥ 0`, MGF bound on `symmSuppFunc S₀ (T z - E[T])`:
  have hmgf : ∀ s : ℝ, 0 ≤ s →
      ∫ z, Real.exp (s * symmSuppFunc S₀ (T z - ∫ z', T z' ∂stdGauss m)) ∂stdGauss m ≤
        Real.exp (s * (4 * b * gaussWidth S₀) + 8 * b ^ 2 * K ^ 2 * s ^ 2) := fun s hs => by
    let Φ : EuclideanSpace ℝ (Fin d) → ℝ := fun x => Real.exp (s * symmSuppFunc S₀ x)
    have hΦ_conv : ConvexOn ℝ Set.univ Φ := by
      refine ⟨convex_univ, fun x _ y _ a b' ha hb' hab => ?_⟩
      dsimp [Φ]
      have h1 : symmSuppFunc S₀ (a • x + b' • y) ≤ a * symmSuppFunc S₀ x + b' * symmSuppFunc S₀ y :=
        (symmSuppFunc_convexOn hS₀_ne hS₀_bd).2 (Set.mem_univ x) (Set.mem_univ y) ha hb' hab
      calc Real.exp (s * symmSuppFunc S₀ (a • x + b' • y))
          ≤ Real.exp (a * (s * symmSuppFunc S₀ x) + b' * (s * symmSuppFunc S₀ y)) :=
            Real.exp_le_exp.mpr (by nlinarith)
        _ ≤ a * Real.exp (s * symmSuppFunc S₀ x) + b' * Real.exp (s * symmSuppFunc S₀ y) :=
            convexOn_exp.2 (Set.mem_univ _) (Set.mem_univ _) ha hb' hab
    have hΦ_cont : Continuous Φ := Real.continuous_exp.comp (continuous_const.mul hsymm_cont)
    have hΦ_nn : ∀ x, 0 ≤ Φ x := fun _ => (Real.exp_pos _).le
    have hΦ_bd : ∀ x, Φ x ≤ 1 * Real.exp ((s * K) * ‖x‖) := fun x => by
      rw [one_mul]; dsimp [Φ]; refine Real.exp_le_exp.mpr ?_
      have h00 : symmSuppFunc S₀ 0 = 0 := by
        unfold symmSuppFunc suppFunc; simp [hS₀_ne]
      have h1 := symmSuppFunc_lipschitz hS₀_ne hS₀_bd x 0
      rw [h00, sub_zero, sub_zero, abs_of_nonneg (symmSuppFunc_nonneg h0 hS₀_bd x)] at h1
      nlinarith [hs]
    have hcomp := gaussian_pisier_comparison hb.le hT_lip hΦ_conv hΦ_cont hΦ_nn
      zero_le_one (mul_nonneg hs hK.le) hΦ_bd
    -- Homogeneity of `symmSuppFunc`: `symmSuppFunc S₀ (r • w) = r * symmSuppFunc S₀ w` for `r ≥ 0`!
    have hhom : ∀ w, symmSuppFunc S₀ ((Real.pi / 2 * b) • w) = (Real.pi / 2 * b) * symmSuppFunc S₀ w := fun w => by
      have hr : 0 ≤ Real.pi / 2 * b := by positivity
      have hS_hom : ∀ (S : Set (EuclideanSpace ℝ (Fin d))), S.Nonempty → (∀ v ∈ S, ‖v‖ ≤ K) →
          suppFunc S ((Real.pi / 2 * b) • w) = (Real.pi / 2 * b) * suppFunc S w := fun S hSne hSbd => by
        unfold suppFunc
        have him : (fun v => inner ℝ ((Real.pi / 2 * b) • w) v) '' S =
            ((Real.pi / 2 * b) * ·) '' ((fun v => inner ℝ w v) '' S) := by
          ext r; simp only [Set.mem_image]; constructor
          · rintro ⟨v, hv, rfl⟩; exact ⟨inner ℝ w v, ⟨v, hv, rfl⟩, by rw [real_inner_smul_left]⟩
          · rintro ⟨_, ⟨v, hv, rfl⟩, rfl⟩; exact ⟨v, hv, by rw [real_inner_smul_left]⟩
        rw [him]
        have hbd : BddAbove ((fun v => inner ℝ w v) '' S) :=
          ⟨‖w‖ * K, by
            rintro _ ⟨v, hv, rfl⟩
            exact le_trans (real_inner_le_norm w v) (mul_le_mul_of_nonneg_left (hSbd v hv) (norm_nonneg w))⟩
        refine IsLUB.csSup_eq (a := (Real.pi / 2 * b) * sSup ((fun v => inner ℝ w v) '' S)) ?_ ((hSne.image _).image _)
        have hlub := isLUB_csSup (hSne.image _) hbd
        refine ⟨?_, ?_⟩
        · rintro _ ⟨y, hy, rfl⟩; exact mul_le_mul_of_nonneg_left (hlub.1 hy) hr
        · intro m hm
          rcases eq_or_lt_of_le hr with hr0 | hrpos
          · have h1 := hm ⟨_, (hSne.image _).some_mem, rfl⟩
            dsimp only at h1; rw [← hr0, zero_mul] at h1 ⊢; exact h1
          · have h2 : sSup ((fun v => inner ℝ w v) '' S) ≤ m / (Real.pi / 2 * b) :=
              hlub.2 fun y hy => (le_div_iff₀' hrpos).mpr (hm ⟨y, hy, rfl⟩)
            exact (le_div_iff₀' hrpos).mp h2
      exact hS_hom _ (hS₀_ne.mono Set.subset_union_left)
        (fun v hv => by rcases hv with hv | ⟨u, hu, rfl⟩; exact hS₀_bd v hv; rw [norm_neg]; exact hS₀_bd u hu)
    set s' := s * (Real.pi / 2 * b)
    have hs'_nn : 0 ≤ s' := by dsimp [s']; positivity
    have hsc := gaussian_pisier_scalar_mgf hK.le (symmSuppFunc_lipschitz hS₀_ne hS₀_bd) s'
    set E_h := ∫ w, symmSuppFunc S₀ w ∂stdGauss d
    have hR_rew : ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d =
        Real.exp (s' * E_h) * ∫ w, Real.exp (s' * (symmSuppFunc S₀ w - E_h)) ∂stdGauss d := by
      rw [← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp [Φ, s']; rw [hhom w, ← Real.exp_add]; congr 1; ring
    have hR_le : ∫ w, Φ ((Real.pi / 2 * b) • w) ∂stdGauss d ≤
        Real.exp (s' * E_h + (Real.pi ^ 2 / 8) * K ^ 2 * s' ^ 2) := by
      rw [hR_rew, Real.exp_add]
      exact mul_le_mul_of_nonneg_left hsc (Real.exp_pos _).le
    refine le_trans hcomp (le_trans hR_le (Real.exp_le_exp.mpr ?_))
    have hterm1 : s' * E_h ≤ s * (4 * b * gaussWidth S₀) := by
      have h1 : s' * E_h ≤ s' * (2 * gaussWidth S₀) := mul_le_mul_of_nonneg_left hE_symm hs'_nn
      have h2 : s' * (2 * gaussWidth S₀) = s * (Real.pi * b * gaussWidth S₀) := by dsimp [s']; ring
      have h3 : Real.pi * b * gaussWidth S₀ ≤ 4 * b * gaussWidth S₀ := by
        have hbw : 0 ≤ b * gaussWidth S₀ := mul_nonneg hb.le hw_nn
        nlinarith [hpi4, hbw]
      nlinarith [h1, h2, h3, hs]
    have hterm2 : (Real.pi ^ 2 / 8) * K ^ 2 * s' ^ 2 ≤ 8 * b ^ 2 * K ^ 2 * s ^ 2 := by
      have heq : (Real.pi ^ 2 / 8) * K ^ 2 * s' ^ 2 = (Real.pi ^ 4 / 32) * (b ^ 2 * K ^ 2 * s ^ 2) := by
        dsimp [s']; ring
      have hpi4_le : Real.pi ^ 4 / 32 ≤ 8 := by
        have h1 : Real.pi ^ 4 ≤ (4 : ℝ) ^ 4 := pow_le_pow_left₀ hpi0.le hpi4 4
        linarith
      rw [heq]
      have hnn : 0 ≤ b ^ 2 * K ^ 2 * s ^ 2 := by positivity
      nlinarith [hpi4_le, hnn]
    linarith
  -- Exponential Markov at `s = u / (16 * b^2 * K^2) ≥ 0`:
  set s := u / (16 * b ^ 2 * K ^ 2)
  have hs_nn : 0 ≤ s := by dsimp [s]; positivity
  set μT := ∫ z', T z' ∂stdGauss m
  set A : Set (EuclideanSpace ℝ (Fin m)) := {z | 4 * b * gaussWidth S₀ + u ≤ symmSuppFunc S₀ (T z - μT)}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const (hsymm_cont.comp (hT_cont.sub continuous_const)).measurable
  have hA_int : Integrable (fun z => Real.exp (s * symmSuppFunc S₀ (T z - μT))) (stdGauss m) :=
    stdGauss_integrable_of_exp_linear
      (Real.continuous_exp.comp (continuous_const.mul (hsymm_cont.comp (hT_cont.sub continuous_const)))).measurable
      (C := Real.exp (s * K * ‖T 0 - μT‖)) (α := s * K * b) (by positivity) (by positivity) fun z => by
        rw [abs_of_pos (Real.exp_pos _), ← Real.exp_add]
        refine Real.exp_le_exp.mpr ?_
        have h00 : symmSuppFunc S₀ 0 = 0 := by unfold symmSuppFunc suppFunc; simp [hS₀_ne]
        have h1 := symmSuppFunc_lipschitz hS₀_ne hS₀_bd (T z - μT) 0
        rw [h00, sub_zero, sub_zero, abs_of_nonneg (symmSuppFunc_nonneg h0 hS₀_bd _)] at h1
        have h2 : ‖T z - μT‖ ≤ ‖T 0 - μT‖ + b * ‖z‖ := by
          have : T z - μT = (T 0 - μT) + (T z - T 0) := by abel
          have htri := norm_add_le (T 0 - μT) (T z - T 0)
          rw [← this] at htri
          have hlip := hT_lip z 0; rw [sub_zero] at hlip; linarith
        have h12 : symmSuppFunc S₀ (T z - μT) ≤ K * (‖T 0 - μT‖ + b * ‖z‖) :=
          le_trans h1 (mul_le_mul_of_nonneg_left h2 hK.le)
        nlinarith [hs_nn, h12]
  have hmarkov : Real.exp (s * (4 * b * gaussWidth S₀ + u)) * (stdGauss m A).toReal ≤
      ∫ z, Real.exp (s * symmSuppFunc S₀ (T z - μT)) ∂stdGauss m := by
    have hind : Real.exp (s * (4 * b * gaussWidth S₀ + u)) * (stdGauss m A).toReal =
        ∫ z, A.indicator (fun _ => Real.exp (s * (4 * b * gaussWidth S₀ + u))) z ∂stdGauss m := by
      rw [integral_indicator_const _ hA_meas]; simp [Measure.real, mul_comm]
    rw [hind]
    refine integral_mono ((integrable_const _).indicator hA_meas) hA_int fun z => ?_
    by_cases hz : z ∈ A
    · rw [Set.indicator_of_mem hz]; exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hz hs_nn)
    · rw [Set.indicator_of_notMem hz]; exact (Real.exp_pos _).le
  have hcomb := le_trans hmarkov (hmgf s hs_nn)
  have hdiv : (stdGauss m A).toReal ≤
      Real.exp (s * (4 * b * gaussWidth S₀) + 8 * b ^ 2 * K ^ 2 * s ^ 2) /
        Real.exp (s * (4 * b * gaussWidth S₀ + u)) :=
    (le_div_iff₀' (Real.exp_pos _)).mpr hcomb
  rw [← Real.exp_sub] at hdiv
  refine le_trans hdiv (Real.exp_le_exp.mpr ?_)
  dsimp [s]
  have hne : b ^ 2 * K ^ 2 ≠ 0 := by positivity
  field_simp [hne]; ring_nf; linarith

end PisierCorollaries

/-! ### Part 4: Flattening `gaussPi d n` & Pure Langevin Chain Fluctuations -/

section LangevinFluctuations

/-- Flattening `Fin n → ℝ^d` onto `ℝ^(n * d)` preserving Euclidean norm and `gaussPi d n`. -/
noncomputable def finProdToEuc (d n : ℕ) (W : Fin n → EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin (n * d)) :=
  (EuclideanSpace.equiv (Fin (n * d)) ℝ).symm
    (fun k => (W (finProdFinEquiv.symm k).1).ofLp (finProdFinEquiv.symm k).2)

/-- Inverse of `finProdToEuc d n`. -/
noncomputable def eucToFinProd (d n : ℕ) (z : EuclideanSpace ℝ (Fin (n * d))) :
    Fin n → EuclideanSpace ℝ (Fin d) :=
  fun i => (EuclideanSpace.equiv (Fin d) ℝ).symm (fun j => z.ofLp (finProdFinEquiv (i, j)))

lemma eucToFinProd_finProdToEuc (d n : ℕ) (W : Fin n → EuclideanSpace ℝ (Fin d)) :
    eucToFinProd d n (finProdToEuc d n W) = W := by
  funext i; ext j
  change (W (finProdFinEquiv.symm (finProdFinEquiv (i, j))).1).ofLp
      (finProdFinEquiv.symm (finProdFinEquiv (i, j))).2 = (W i).ofLp j
  rw [Equiv.symm_apply_apply]

lemma finProdToEuc_eucToFinProd (d n : ℕ) (z : EuclideanSpace ℝ (Fin (n * d))) :
    finProdToEuc d n (eucToFinProd d n z) = z := by
  ext k
  change z.ofLp (finProdFinEquiv ((finProdFinEquiv.symm k).1, (finProdFinEquiv.symm k).2)) = z.ofLp k
  rw [Prod.mk.eta, Equiv.apply_symm_apply]

lemma continuous_finProdToEuc (d n : ℕ) : Continuous (finProdToEuc d n) := by
  unfold finProdToEuc
  exact (EuclideanSpace.equiv (Fin (n * d)) ℝ).symm.continuous.comp
    (continuous_pi fun k =>
      (EuclideanSpace.proj (finProdFinEquiv.symm k).2).continuous.comp
        (continuous_apply (finProdFinEquiv.symm k).1))

lemma continuous_eucToFinProd (d n : ℕ) : Continuous (eucToFinProd d n) := by
  unfold eucToFinProd
  exact continuous_pi fun i =>
    (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp
      (continuous_pi fun j => (EuclideanSpace.proj (finProdFinEquiv (i, j))).continuous)

lemma norm_sq_finProdToEuc (d n : ℕ) (W : Fin n → EuclideanSpace ℝ (Fin d)) :
    ‖finProdToEuc d n W‖ ^ 2 = ∑ i : Fin n, ‖W i‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
  rw [Fintype.sum_equiv finProdFinEquiv.symm
    (fun k => ((finProdToEuc d n W).ofLp k) ^ 2)
    (fun p : Fin n × Fin d => ((W p.1).ofLp p.2) ^ 2)
    (fun _ => rfl)]
  exact Fintype.sum_prod_type _

lemma norm_sq_sub_finProdToEuc (d n : ℕ) (W₁ W₂ : Fin n → EuclideanSpace ℝ (Fin d)) :
    ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖ ^ 2 = ∑ i : Fin n, ‖W₁ i - W₂ i‖ ^ 2 := by
  have hsub : finProdToEuc d n W₁ - finProdToEuc d n W₂ = finProdToEuc d n (fun i => W₁ i - W₂ i) := by
    ext k; simp [finProdToEuc]
  rw [hsub, norm_sq_finProdToEuc]

lemma inner_finProdToEuc (d n : ℕ) (W : Fin n → EuclideanSpace ℝ (Fin d))
    (t : EuclideanSpace ℝ (Fin (n * d))) :
    inner ℝ (finProdToEuc d n W) t = ∑ i : Fin n, inner ℝ (W i) (eucToFinProd d n t i) := by
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial]
  rw [Fintype.sum_equiv finProdFinEquiv.symm
    (fun k => t.ofLp k * (finProdToEuc d n W).ofLp k)
    (fun p : Fin n × Fin d => (eucToFinProd d n t p.1).ofLp p.2 * (W p.1).ofLp p.2)
    (fun k => by
      change t.ofLp k * (W (finProdFinEquiv.symm k).1).ofLp (finProdFinEquiv.symm k).2 =
        t.ofLp (finProdFinEquiv ((finProdFinEquiv.symm k).1, (finProdFinEquiv.symm k).2)) *
          (W (finProdFinEquiv.symm k).1).ofLp (finProdFinEquiv.symm k).2
      rw [Prod.mk.eta, Equiv.apply_symm_apply])]
  exact Fintype.sum_prod_type _

/-- Pushforward of `gaussPi d n` under `finProdToEuc d n` is `stdGauss (n * d)`. -/
lemma gaussPi_map_finProdToEuc (d n : ℕ) :
    (gaussPi d n).map (finProdToEuc d n) = stdGauss (n * d) := by
  have hmeas := (continuous_finProdToEuc d n).measurable
  have hprob : IsProbabilityMeasure ((gaussPi d n).map (finProdToEuc d n)) :=
    ⟨by rw [Measure.map_apply hmeas MeasurableSet.univ]; simp⟩
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_stdGaussian, charFun_apply]
  have hcont_exp : Continuous (fun x : EuclideanSpace ℝ (Fin (n * d)) =>
      Complex.exp (↑(inner ℝ x t) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp ((innerSL ℝ).flip t).continuous).mul continuous_const)
  rw [MeasureTheory.integral_map hmeas.aemeasurable hcont_exp.aestronglyMeasurable]
  have hprod : (fun W : Fin n → EuclideanSpace ℝ (Fin d) =>
      Complex.exp (↑(inner ℝ (finProdToEuc d n W) t) * Complex.I)) =
      fun W => ∏ i : Fin n, Complex.exp (↑(inner ℝ (W i) (eucToFinProd d n t i)) * Complex.I) :=
    funext fun W => by
      rw [inner_finProdToEuc, ← Complex.exp_sum]
      congr 1; push_cast; rw [Finset.sum_mul]
  rw [hprod]
  unfold gaussPi
  rw [MeasureTheory.integral_fintype_prod_eq_prod
    (f := fun (i : Fin n) (x : EuclideanSpace ℝ (Fin d)) =>
      Complex.exp (↑(inner ℝ x (eucToFinProd d n t i)) * Complex.I))]
  have hcf : ∀ i : Fin n,
      (∫ x, Complex.exp (↑(inner ℝ x (eucToFinProd d n t i)) * Complex.I) ∂stdGauss d) =
        Complex.exp (-((‖eucToFinProd d n t i‖ : ℂ) ^ 2) / 2) := fun i => by
    have h := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (eucToFinProd d n t i)
    rwa [charFun_apply] at h
  simp_rw [hcf, ← Complex.exp_sum]
  have hnorm_sum : ‖t‖ ^ 2 = ∑ i : Fin n, ‖eucToFinProd d n t i‖ ^ 2 := by
    have h := norm_sq_finProdToEuc d n (eucToFinProd d n t)
    rwa [finProdToEuc_eucToFinProd] at h
  have hnorm_c : (‖t‖ : ℂ) ^ 2 = ∑ i : Fin n, (‖eucToFinProd d n t i‖ : ℂ) ^ 2 := by
    exact_mod_cast hnorm_sum
  congr 1
  rw [hnorm_c, ← Finset.sum_div, ← Finset.sum_neg_distrib]

/-- **Lipschitzness of `langChain` in its Gaussian innovations (`main.tex` lines 1622–1624)**:
`‖langChain n x₀ W₁ - langChain n x₀ W₂‖ ≤ √(2 θ) * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖`. -/
theorem langChain_lipschitz_in_noise {d : ℕ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    {L₁ L₂ θ t : ℝ} (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x₀ : EuclideanSpace ℝ (Fin d)) (n : ℕ)
    (W₁ W₂ : Fin n → EuclideanSpace ℝ (Fin d)) :
    ‖langChain gH₁ y θ t n x₀ W₁ - langChain gH₁ y θ t n x₀ W₂‖ ≤
      Real.sqrt (2 * θ) * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖ := by
  have ht4 : t ≤ 1 / 4 := by nlinarith [hObj.hL₂]
  have h1t : 0 ≤ 1 - t := by linarith
  -- First prove weighted ℓ¹ bound by induction on `n`:
  have hsum_bd : ∀ (k : ℕ) (U₁ U₂ : Fin k → EuclideanSpace ℝ (Fin d)),
      ‖langChain gH₁ y θ t k x₀ U₁ - langChain gH₁ y θ t k x₀ U₂‖ ≤
        Real.sqrt (2 * t * θ) * ∑ i : Fin k, (1 - t) ^ (k - 1 - i.1) * ‖U₁ i - U₂ i‖ := by
    intro k; induction k with
    | zero => intro U₁ U₂; simp [langChain]
    | succ k ih =>
        intro U₁ U₂
        dsimp [langChain]
        set p₁ := langChain gH₁ y θ t k x₀ (fun i => U₁ ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        set p₂ := langChain gH₁ y θ t k x₀ (fun i => U₂ ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        have hsp : (langMap gH₁ y t p₁ + Real.sqrt (2 * t * θ) • U₁ ⟨k, Nat.lt_succ_self k⟩) -
            (langMap gH₁ y t p₂ + Real.sqrt (2 * t * θ) • U₂ ⟨k, Nat.lt_succ_self k⟩) =
            (langMap gH₁ y t p₁ - langMap gH₁ y t p₂) +
              Real.sqrt (2 * t * θ) • (U₁ ⟨k, Nat.lt_succ_self k⟩ - U₂ ⟨k, Nat.lt_succ_self k⟩) := by
          module
        rw [hsp]
        have htri := norm_add_le (langMap gH₁ y t p₁ - langMap gH₁ y t p₂)
          (Real.sqrt (2 * t * θ) • (U₁ ⟨k, Nat.lt_succ_self k⟩ - U₂ ⟨k, Nat.lt_succ_self k⟩))
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)] at htri
        have h1 := langMap_lip hObj ht0.le htM y p₁ p₂
        have h2 := ih (fun i => U₁ ⟨i.1, Nat.lt_succ_of_lt i.2⟩) (fun i => U₂ ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        have hsplit_sum : ∑ i : Fin (k + 1), (1 - t) ^ (k - i.1) * ‖U₁ i - U₂ i‖ =
            (1 - t) * (∑ i : Fin k, (1 - t) ^ (k - 1 - i.1) * ‖U₁ ⟨i.1, Nat.lt_succ_of_lt i.2⟩ - U₂ ⟨i.1, Nat.lt_succ_of_lt i.2⟩‖) +
            ‖U₁ ⟨k, Nat.lt_succ_self k⟩ - U₂ ⟨k, Nat.lt_succ_self k⟩‖ := by
          rw [Fin.sum_univ_castSucc]
          have hlast : (1 - t) ^ (k - (Fin.last k).1) * ‖U₁ (Fin.last k) - U₂ (Fin.last k)‖ =
              ‖U₁ ⟨k, Nat.lt_succ_self k⟩ - U₂ ⟨k, Nat.lt_succ_self k⟩‖ := by simp [Fin.last]
          rw [hlast, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun i _ => ?_
          have hi : i.1 < k := i.2
          have hexp : k - i.1 = (k - 1 - i.1) + 1 := by omega
          have hcast : i.castSucc = ⟨i.1, Nat.lt_succ_of_lt i.2⟩ := rfl
          simp only [hcast, hexp, pow_succ]; ring
        rw [hsplit_sum]
        nlinarith [htri, h1, h2, h1t, Real.sqrt_nonneg (2 * t * θ)]
  -- Apply Cauchy–Schwarz to the weighted sum:
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun i : Fin n => (1 - t) ^ (n - 1 - i.1))
    (fun i : Fin n => ‖W₁ i - W₂ i‖)
  have hgeom : ∑ i : Fin n, ((1 - t) ^ (n - 1 - i.1)) ^ 2 ≤ t⁻¹ := by
    have hrew : ∑ i : Fin n, ((1 - t) ^ (n - 1 - i.1)) ^ 2 = ∑ j ∈ Finset.range n, ((1 - t) ^ 2) ^ j := by
      have h1 : ∑ i : Fin n, ((1 - t) ^ (n - 1 - i.1)) ^ 2 = ∑ i : Fin n, ((1 - t) ^ 2) ^ (n - 1 - i.1) :=
        Finset.sum_congr rfl fun i _ => by rw [← pow_mul, mul_comm, pow_mul]
      rw [h1]
      have hrev := Fintype.sum_equiv (Fin.revPerm (n := n))
        (fun i : Fin n => ((1 - t) ^ 2) ^ (n - 1 - i.1))
        (fun j : Fin n => ((1 - t) ^ 2) ^ j.1)
        (fun i => by congr 1; simp [Fin.revPerm, Fin.rev]; omega)
      rw [hrev, Fin.sum_univ_eq_sum_range (fun j => ((1 - t) ^ 2) ^ j) n]
    rw [hrew, geom_sum_eq (by nlinarith : (1 - t) ^ 2 ≠ 1)]
    have hden : 0 < 1 - (1 - t) ^ 2 := by nlinarith
    have hnum : 1 - ((1 - t) ^ 2) ^ n ≤ 1 := by linarith [pow_nonneg (sq_nonneg (1 - t)) n]
    have hneg_div : (((1 - t) ^ 2) ^ n - 1) / ((1 - t) ^ 2 - 1) = (1 - ((1 - t) ^ 2) ^ n) / (1 - (1 - t) ^ 2) := by
      rw [← neg_div_neg_eq]; ring_nf
    rw [hneg_div]
    calc (1 - ((1 - t) ^ 2) ^ n) / (1 - (1 - t) ^ 2)
        ≤ 1 / (1 - (1 - t) ^ 2) := div_le_div_of_nonneg_right hnum hden.le
      _ ≤ 1 / t := one_div_le_one_div_of_le ht0 (by nlinarith)
      _ = t⁻¹ := one_div t
  have hsq_sum : (∑ i : Fin n, (1 - t) ^ (n - 1 - i.1) * ‖W₁ i - W₂ i‖) ^ 2 ≤
      t⁻¹ * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖ ^ 2 := by
    rw [norm_sq_sub_finProdToEuc]
    exact le_trans hcs (mul_le_mul_of_nonneg_right hgeom (Finset.sum_nonneg fun _ _ => sq_nonneg _))
  have hsqrt_sum : ∑ i : Fin n, (1 - t) ^ (n - 1 - i.1) * ‖W₁ i - W₂ i‖ ≤
      Real.sqrt t⁻¹ * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖ := by
    have h := Real.sqrt_le_sqrt hsq_sum
    rwa [Real.sqrt_sq (Finset.sum_nonneg fun _ _ => mul_nonneg (pow_nonneg h1t _) (norm_nonneg _)),
      Real.sqrt_mul (inv_nonneg.mpr ht0.le), Real.sqrt_sq (norm_nonneg _)] at h
  calc ‖langChain gH₁ y θ t n x₀ W₁ - langChain gH₁ y θ t n x₀ W₂‖
      ≤ Real.sqrt (2 * t * θ) * ∑ i : Fin n, (1 - t) ^ (n - 1 - i.1) * ‖W₁ i - W₂ i‖ := hsum_bd n W₁ W₂
    _ ≤ Real.sqrt (2 * t * θ) * (Real.sqrt t⁻¹ * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖) :=
        mul_le_mul_of_nonneg_left hsqrt_sum (Real.sqrt_nonneg _)
    _ = Real.sqrt (2 * θ) * ‖finProdToEuc d n W₁ - finProdToEuc d n W₂‖ := by
        rw [← mul_assoc, ← Real.sqrt_mul (by positivity),
          show 2 * t * θ * t⁻¹ = 2 * θ by field_simp [ht0.ne']]

/-- **Pure Langevin chain support-functional fluctuation tail (`main.tex` lines 1640–1647)**:
under `gaussPi d n`, for any bounded `S₀ ∋ 0` of radius `K > 0` and any `u ≥ 0`:
`P(sup_{v ∈ S₀} |⟨v, X_n - E[X_n]⟩| ≥ 4 √(2 θ) w(S₀) + u) ≤ exp(-u² / (64 θ K²))`.
Setting `u = 8 √θ K L` gives probability `≤ exp(-L²)`. -/
theorem langChain_fluctuation_supp_tail {d : ℕ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    {L₁ L₂ θ t : ℝ} (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x₀ : EuclideanSpace ℝ (Fin d)) (n : ℕ)
    {S₀ : Set (EuclideanSpace ℝ (Fin d))} {K : ℝ} (hK : 0 < K)
    (h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀) (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ K)
    {u : ℝ} (hu : 0 ≤ u) :
    (gaussPi d n {W | 4 * Real.sqrt (2 * θ) * gaussWidth S₀ + u ≤
        symmSuppFunc S₀ (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)}).toReal ≤
      Real.exp (-u ^ 2 / (64 * θ * K ^ 2)) := by
  let T : EuclideanSpace ℝ (Fin (n * d)) → EuclideanSpace ℝ (Fin d) :=
    fun z => langChain gH₁ y θ t n x₀ (eucToFinProd d n z)
  have hT_lip : ∀ z₁ z₂, ‖T z₁ - T z₂‖ ≤ Real.sqrt (2 * θ) * ‖z₁ - z₂‖ := fun z₁ z₂ => by
    have h := langChain_lipschitz_in_noise hObj hθ ht0 htM y x₀ n (eucToFinProd d n z₁) (eucToFinProd d n z₂)
    rwa [finProdToEuc_eucToFinProd, finProdToEuc_eucToFinProd] at h
  have hT_mean : ∫ z', T z' ∂stdGauss (n * d) = langMean gH₁ y θ t n x₀ := by
    have hcont : Continuous T :=
      ((langChain_continuous hObj y θ t n).comp (continuous_const.prodMk (continuous_eucToFinProd d n)))
    have hmap := MeasureTheory.integral_map (μ := gaussPi d n)
      (continuous_finProdToEuc d n).measurable.aemeasurable
      (by rw [gaussPi_map_finProdToEuc]; exact hcont.aestronglyMeasurable) (f := T)
    rw [gaussPi_map_finProdToEuc] at hmap
    rw [hmap]
    unfold langMean
    refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
    dsimp [T]; rw [eucToFinProd_finProdToEuc]
  have htail := gaussian_pisier_vector_supp_tail (T := T) (b := Real.sqrt (2 * θ)) (K := K)
    (Real.sqrt_pos.mpr (by positivity)) hK hT_lip h0 hS₀_bd hu
  rw [hT_mean, Real.sq_sqrt (by positivity), show 32 * (2 * θ) * K ^ 2 = 64 * θ * K ^ 2 by ring] at htail
  have hset_eq : {W : Fin n → EuclideanSpace ℝ (Fin d) | 4 * Real.sqrt (2 * θ) * gaussWidth S₀ + u ≤
        symmSuppFunc S₀ (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)} =
      (finProdToEuc d n) ⁻¹' {z | 4 * Real.sqrt (2 * θ) * gaussWidth S₀ + u ≤
        symmSuppFunc S₀ (T z - langMean gH₁ y θ t n x₀)} := by
    ext W; simp [T, eucToFinProd_finProdToEuc]
  have hS_meas : MeasurableSet {z : EuclideanSpace ℝ (Fin (n * d)) |
      4 * Real.sqrt (2 * θ) * gaussWidth S₀ + u ≤
        symmSuppFunc S₀ (T z - langMean gH₁ y θ t n x₀)} := by
    have hsymm_cont : Continuous (symmSuppFunc S₀) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / (K + 1), by positivity, fun v hv => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hv
      calc |symmSuppFunc S₀ v - symmSuppFunc S₀ x| ≤ K * ‖v - x‖ := symmSuppFunc_lipschitz ⟨0, h0⟩ hS₀_bd v x
        _ < (K + 1) * (ε / (K + 1)) := by nlinarith [norm_nonneg (v - x)]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    have hT_cont : Continuous T :=
      (langChain_continuous hObj y θ t n).comp (continuous_const.prodMk (continuous_eucToFinProd d n))
    exact measurableSet_le measurable_const (hsymm_cont.comp (hT_cont.sub continuous_const)).measurable
  rw [hset_eq, ← Measure.map_apply (continuous_finProdToEuc d n).measurable hS_meas, gaussPi_map_finProdToEuc]
  exact htail

/-- Norm fluctuation tail (`S₀ = closedBall 0 1`, `main.tex` line 1646):
`P(‖X_n - E[X_n]‖ ≥ 4 √(2 θ d) + u) ≤ exp(-u² / (64 θ))`. -/
theorem langChain_fluctuation_norm_tail {d : ℕ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    {L₁ L₂ θ t : ℝ} (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x₀ : EuclideanSpace ℝ (Fin d)) (n : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    (gaussPi d n {W | 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) + u ≤
        ‖langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀‖}).toReal ≤
      Real.exp (-u ^ 2 / (64 * θ)) := by
  let B : Set (EuclideanSpace ℝ (Fin d)) := Metric.closedBall 0 1
  have h0B : (0 : EuclideanSpace ℝ (Fin d)) ∈ B := by simp [B]
  have hB_bd : ∀ v ∈ B, ‖v‖ ≤ 1 := fun v hv => by simpa [B, Metric.mem_closedBall, dist_zero_right] using hv
  have hsupp_B : ∀ x : EuclideanSpace ℝ (Fin d), suppFunc B x = ‖x‖ := fun x => by
    unfold suppFunc
    refine IsGreatest.csSup_eq ⟨?_, ?_⟩
    · by_cases hx : x = 0
      · subst hx; exact ⟨0, h0B, by simp⟩
      · refine ⟨(‖x‖)⁻¹ • x, ?_, ?_⟩
        · simp [B, Metric.mem_closedBall, dist_zero_right, norm_smul,
            inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]
        · dsimp only
          rw [real_inner_smul_right, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
            inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx), one_mul]
    · rintro _ ⟨v, hv, rfl⟩
      exact le_trans (real_inner_le_norm x v) (mul_le_of_le_one_right (norm_nonneg x) (hB_bd v hv))
  have hsymm_B : ∀ x, symmSuppFunc B x = ‖x‖ := fun x => by
    rw [symmSuppFunc_eq_max ⟨0, h0B⟩ hB_bd x, hsupp_B x, hsupp_B (-x), norm_neg, max_self]
  have hw_B : gaussWidth B ≤ Real.sqrt (d : ℝ) := by
    unfold gaussWidth; simp_rw [hsupp_B]
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    have hj := sq_integral_le_integral_sq (P := stdGauss d) (f := fun w : EuclideanSpace ℝ (Fin d) => ‖w‖)
      hn1 (stdGauss_integrable_norm_pow d 2)
    rw [stdGauss_integral_norm_sq d] at hj
    have h := Real.sqrt_le_sqrt hj
    rwa [Real.sqrt_sq (integral_nonneg fun _ => norm_nonneg _)] at h
  have htail := langChain_fluctuation_supp_tail hObj hθ ht0 htM y x₀ n (S₀ := B) (K := 1)
    zero_lt_one h0B hB_bd hu
  simp_rw [hsymm_B, one_pow, mul_one] at htail
  have hsub : {W | 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) + u ≤
        ‖langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀‖} ⊆
      {W | 4 * Real.sqrt (2 * θ) * gaussWidth B + u ≤
        ‖langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀‖} := fun W hW => by
    change 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) + u ≤ _ at hW
    change 4 * Real.sqrt (2 * θ) * gaussWidth B + u ≤ _
    have : 4 * Real.sqrt (2 * θ) * gaussWidth B ≤ 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) :=
      mul_le_mul_of_nonneg_left hw_B (by positivity)
    linarith
  exact le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)) htail

/-- 1D directional fluctuation tail (`main.tex` line 1647): for any unit vector `e` (`‖e‖ ≤ 1`),
`P(|⟨e, X_n - E[X_n]⟩| ≥ 4 √(2 θ) + u) ≤ exp(-u² / (64 θ))`. -/
theorem langChain_fluctuation_dir_tail {d : ℕ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    {L₁ L₂ θ t : ℝ} (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x₀ : EuclideanSpace ℝ (Fin d)) (n : ℕ)
    {e : EuclideanSpace ℝ (Fin d)} (he : ‖e‖ ≤ 1) {u : ℝ} (hu : 0 ≤ u) :
    (gaussPi d n {W | 4 * Real.sqrt (2 * θ) + u ≤
        |inner ℝ e (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)|}).toReal ≤
      Real.exp (-u ^ 2 / (64 * θ)) := by
  let S : Set (EuclideanSpace ℝ (Fin d)) := {0, e}
  have h0S : (0 : EuclideanSpace ℝ (Fin d)) ∈ S := by simp [S]
  have hS_bd : ∀ v ∈ S, ‖v‖ ≤ 1 := fun v hv => by
    rcases hv with rfl | rfl; simp; exact he
  have hsupp_S : ∀ x : EuclideanSpace ℝ (Fin d), suppFunc S x = max 0 (inner ℝ x e) := fun x => by
    unfold suppFunc
    have him : (fun v => inner ℝ x v) '' S = {0, inner ℝ x e} := by
      ext r; simp [S]
    rw [him]
    refine IsGreatest.csSup_eq ⟨?_, ?_⟩
    · rcases le_total 0 (inner ℝ x e) with h | h
      · rw [max_eq_right h]; simp
      · rw [max_eq_left h]; simp
    · rintro r (rfl | rfl); exact le_max_left _ _; exact le_max_right _ _
  have hw_S : gaussWidth S ≤ 1 := by
    unfold gaussWidth; simp_rw [hsupp_S]
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    have h1 : ∫ w, max (0 : ℝ) (inner ℝ w e) ∂stdGauss d ≤ ∫ w, |inner ℝ e w| ∂stdGauss d :=
      integral_mono
        (Integrable.mono' (hn1.const_mul ‖e‖)
          (continuous_const.max ((innerSL ℝ).flip e).continuous).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_nonneg (le_max_left _ _)]
            exact max_le (by positivity) (le_trans (real_inner_le_norm w e) (by rw [mul_comm]))))
        (Integrable.mono' (hn1.const_mul ‖e‖)
          (continuous_abs.comp (innerSL ℝ e).continuous).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_abs]; exact abs_real_inner_le_norm e w))
        fun w => max_le (abs_nonneg _) (by rw [real_inner_comm]; exact le_abs_self _)
    have hsq := sq_integral_le_integral_sq (P := stdGauss d) (f := fun w => |inner ℝ e w|)
      (Integrable.mono' (hn1.const_mul ‖e‖)
        (continuous_abs.comp (innerSL ℝ e).continuous).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs, abs_abs]; exact abs_real_inner_le_norm e w))
      (Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖e‖ ^ 2))
        ((continuous_abs.comp (innerSL ℝ e).continuous).pow 2).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), sq_abs]
          have h := abs_real_inner_le_norm e w
          have h2 := sq_le_sq' (by linarith [abs_nonneg (inner ℝ e w), mul_nonneg (norm_nonneg e) (norm_nonneg w)]) h
          rw [sq_abs, mul_pow] at h2; exact h2))
    simp_rw [sq_abs] at hsq
    rw [stdGauss_integral_inner_sq e] at hsq
    have h2 : ∫ w, |inner ℝ e w| ∂stdGauss d ≤ ‖e‖ := by
      have h := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq (integral_nonneg fun _ => abs_nonneg _), Real.sqrt_sq (norm_nonneg e)] at h
    linarith
  have htail := langChain_fluctuation_supp_tail hObj hθ ht0 htM y x₀ n (S₀ := S) (K := 1)
    zero_lt_one h0S hS_bd hu
  simp only [one_pow, mul_one] at htail
  have hsub : {W | 4 * Real.sqrt (2 * θ) + u ≤
        |inner ℝ e (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)|} ⊆
      {W | 4 * Real.sqrt (2 * θ) * gaussWidth S + u ≤
        symmSuppFunc S (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)} := fun W hW => by
    change 4 * Real.sqrt (2 * θ) + u ≤ _ at hW
    change 4 * Real.sqrt (2 * θ) * gaussWidth S + u ≤ _
    have heS : e ∈ S := by simp [S]
    have h1 := abs_inner_le_symmSuppFunc hS_bd heS (langChain gH₁ y θ t n x₀ W - langMean gH₁ y θ t n x₀)
    have h2 : 4 * Real.sqrt (2 * θ) * gaussWidth S ≤ 4 * Real.sqrt (2 * θ) * 1 :=
      mul_le_mul_of_nonneg_left hw_S (by positivity)
    linarith
  exact le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)) htail

/-- Finite-time mean convergence to the exact Gibbs mean `x̄_y` (`main.tex` lines 1619–1622):
combining `tendsto_langMean_stat` (distance from `y` to `x_min` is `≤ L₁`) and
`norm_langStatMean_sub_gibbsMean_le` (`eq:bias`),
`‖langMean gH₁ y θ t n y - gibbsMean H₁ θ y‖ ≤ (1 - t)^n * (L₁ + √(2 θ d)) + 12 √(t (1 + L₂) θ d)`. -/
theorem norm_langMean_sub_gibbsMean_le {d : ℕ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    {L₁ L₂ θ t : ℝ} (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y : EuclideanSpace ℝ (Fin d)) (n : ℕ) :
    ‖langMean gH₁ y θ t n y - gibbsMean H₁ θ y‖ ≤
      (1 - t) ^ n * (L₁ + Real.sqrt (2 * θ * (d : ℝ))) +
        12 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := by
  have ht4 : t ≤ 1 / 4 := by nlinarith [hObj.hL₂]
  have h1t : 0 ≤ 1 - t := by linarith
  obtain ⟨x_min, hxmin, _, hdist⟩ := exists_potV_minimizer hObj y
  have hstat := (tendsto_langMean_stat hObj hθ ht0 htM y y).2 hxmin n
  have hbias := norm_langStatMean_sub_gibbsMean_le hObj hθ ht0 htM y
  have hsp : langMean gH₁ y θ t n y - gibbsMean H₁ θ y =
      (langMean gH₁ y θ t n y - langStatMean gH₁ y θ t) +
        (langStatMean gH₁ y θ t - gibbsMean H₁ θ y) := by abel
  rw [hsp]
  have htri := norm_add_le (langMean gH₁ y θ t n y - langStatMean gH₁ y θ t)
    (langStatMean gH₁ y θ t - gibbsMean H₁ θ y)
  have h1 : (1 - t) ^ n * (‖y - x_min‖ + Real.sqrt (2 * θ * (d : ℝ))) ≤
      (1 - t) ^ n * (L₁ + Real.sqrt (2 * θ * (d : ℝ))) :=
    mul_le_mul_of_nonneg_left (by linarith [hdist]) (pow_nonneg h1t n)
  linarith

end LangevinFluctuations

end ML2BCO
