module

public import ML2BCOLean.StageCore

/-!
# Analytical Core for Section 6: Gaussian Hessian, Tail Bounds, Focus Inequality, and Width Derivative

This module proves the four self-contained analytical pillars of Section 6 of `main.tex`:
1. **`gaussHessMat` & Directional Lipschitz IBP** (`gaussHessBilin_le_of_dir_lipschitz`,
   `quad_S_gaussHessMat_S_le`): Gaussian Hessian matrix representation and the single-step
   directional IBP bound `vᵀ S M S v ≤ K_lip ‖v‖ ‖S v‖` (Section 6.2).
2. **Nonneg-Mean Tail Bounds & Sub-Exponential Score Moments** (`abs_gaussGrad_inner_le_of_nonneg_mean`,
   `abs_gaussHessBilin_le_of_nonneg_mean`, `stdGauss_moment_inner_le`,
   `stdGauss_moment_inner_sq_sub_one_le`): Sections 6.1–6.2 bounds without extra dimension blowup.
3. **Focus Inequality (`eq:focus`, Section 6.3)** (`focus_ineq`): proved via vanishing Gaussian
   mollification, smooth bump directional IBP, 2nd-order Taylor expansion, and convexity.
4. **Width Derivative Inequality (`eq:widthderiv`, Section 6.3)** (`width_deriv_ineq`): proved via
   `svd_factorization`, `supportCovMat_properties`, 1D Gaussian IBP monotonicity (`b'(r) ≥ 0`), and
   `gaussian_corr_one_sided_deriv_le` from `HermiteChebyshev.lean`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder

namespace ML2BCO

/-! ### Part 1: Gaussian Hessian Matrix and Directional Lipschitz IBP -/
section GaussHessMatrix

variable {d : ℕ}

/-- Explicit matrix representation of the Gaussian Hessian bilinear form `gaussHessBilin φ z`. -/
noncomputable def gaussHessMat (φ : EuclideanSpace ℝ (Fin d) → ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j =>
    gaussHessBilin φ z (EuclideanSpace.single i 1) (EuclideanSpace.single j 1)

lemma integrable_gaussHessBilin_integrand {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (z u v : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
      φ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)) (stdGauss d) := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hφ
  have hmeas_f : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
      φ (z + w) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)) :=
    (hmeas.comp (continuous_const.add continuous_id).measurable).mul
      (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).measurable
  refine Integrable.mono'
    ((integrable_pow_one_add_norm d (k + 2)).const_mul
      (C * (1 + ‖z‖) ^ k * (2 * ‖u‖ * ‖v‖)))
    hmeas_f.aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => ?_)
  rw [Real.norm_eq_abs, abs_mul]
  have htri : 1 + ‖z + w‖ ≤ (1 + ‖z‖) * (1 + ‖w‖) := by
    have := norm_add_le z w; nlinarith [norm_nonneg z, norm_nonneg w]
  have h1 : |φ (z + w)| ≤ C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by
    calc |φ (z + w)| ≤ C * (1 + ‖z + w‖) ^ k := hbd (z + w)
      _ ≤ C * ((1 + ‖z‖) * (1 + ‖w‖)) ^ k :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
      _ = C * (1 + ‖z‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
  have h2 : |inner ℝ u w * inner ℝ v w - inner ℝ u v| ≤ (2 * ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 2 := by
    calc |inner ℝ u w * inner ℝ v w - inner ℝ u v|
        ≤ |inner ℝ u w * inner ℝ v w| + |inner ℝ u v| := abs_sub _ _
      _ ≤ (‖u‖ * ‖w‖) * (‖v‖ * ‖w‖) + ‖u‖ * ‖v‖ := by
          rw [abs_mul]
          exact add_le_add (mul_le_mul (abs_real_inner_le_norm u w) (abs_real_inner_le_norm v w)
            (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm u v)
      _ ≤ (2 * ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 2 := by
          have hnn : 0 ≤ ‖u‖ * ‖v‖ := by positivity
          nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
  rw [pow_add]
  have h12 := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
  linarith

lemma inner_matApply_gaussHessMat {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (z u v : EuclideanSpace ℝ (Fin d)) :
    inner ℝ u (matApply (gaussHessMat φ z) v) = gaussHessBilin φ z u v := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [dotProduct, star_trivial, matApply_apply, gaussHessMat, Matrix.of_apply, Finset.sum_mul]
  have hterm : ∀ i j : Fin d,
      gaussHessBilin φ z (EuclideanSpace.single i 1) (EuclideanSpace.single j 1) * v j * u i =
        ∫ w, (v j * u i) * (φ (z + w) *
          (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single j (1 : ℝ)) w -
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)))) ∂stdGauss d := fun i j => by
    unfold gaussHessBilin
    rw [integral_const_mul]; ring
  simp_rw [hterm]
  have hsum_j : ∀ i : Fin d,
      ∑ j : Fin d, ∫ w, (v j * u i) * (φ (z + w) *
        (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single j (1 : ℝ)) w -
          inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)))) ∂stdGauss d =
      ∫ w, ∑ j : Fin d, (v j * u i) * (φ (z + w) *
        (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single j (1 : ℝ)) w -
          inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)))) ∂stdGauss d := fun i =>
    (integral_finsetSum Finset.univ fun j _ => (integrable_gaussHessBilin_integrand hφ z _ _).const_mul _).symm
  simp_rw [hsum_j]
  rw [← integral_finsetSum Finset.univ fun i _ =>
    integrable_finsetSum Finset.univ fun j _ => (integrable_gaussHessBilin_integrand hφ z _ _).const_mul _]
  unfold gaussHessBilin
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  dsimp only
  have hcoord : ∀ a : EuclideanSpace ℝ (Fin d), ∀ i : Fin d,
      inner ℝ (EuclideanSpace.single i (1 : ℝ)) a = a i := fun a i => by
    simp [EuclideanSpace.inner_single_left]
  simp_rw [hcoord]
  have huw : inner ℝ u w = ∑ i : Fin d, u i * w i := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp only [dotProduct, star_trivial]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have hvw : inner ℝ v w = ∑ j : Fin d, v j * w j := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp only [dotProduct, star_trivial]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have huv : inner ℝ u v = ∑ i : Fin d, u i * v i := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp only [dotProduct, star_trivial]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have hkr : ∀ i j : Fin d, (EuclideanSpace.single j (1 : ℝ) : EuclideanSpace ℝ (Fin d)) i = if i = j then 1 else 0 :=
    fun i j => by simp [PiLp.single_apply]
  simp_rw [hkr]
  have hsplit : ∑ i : Fin d, ∑ j : Fin d, v j * u i * (φ (z + w) * (w i * w j - if i = j then 1 else 0)) =
      φ (z + w) * ((∑ i : Fin d, u i * w i) * (∑ j : Fin d, v j * w j) - ∑ i : Fin d, u i * v i) := by
    have h1 : ∀ i : Fin d,
        ∑ j : Fin d, v j * u i * (φ (z + w) * (w i * w j - if i = j then 1 else 0)) =
          φ (z + w) * (u i * w i * (∑ j : Fin d, v j * w j) - u i * v i) := fun i => by
      have hexp : ∀ j : Fin d,
          v j * u i * (φ (z + w) * (w i * w j - if i = j then 1 else 0)) =
            φ (z + w) * (u i * w i * (v j * w j)) -
              (if i = j then φ (z + w) * (u i * v j) else 0) := fun j => by
        split_ifs <;> ring
      simp_rw [hexp, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [Finset.sum_ite_eq Finset.univ i]
      simp only [Finset.mem_univ, ↓reduceIte]
      ring
    simp_rw [h1, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_mul]
  rw [hsplit, huw, hvw, huv]

lemma gaussHessMat_isHermitian (φ : EuclideanSpace ℝ (Fin d) → ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : (gaussHessMat φ z).IsHermitian := by
  ext i j
  simp only [Matrix.conjTranspose_apply, star_trivial, gaussHessMat, Matrix.of_apply]
  unfold gaussHessBilin
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  rw [real_inner_comm (EuclideanSpace.single j (1 : ℝ)) (EuclideanSpace.single i (1 : ℝ))]
  ring

lemma gaussHessMat_posSemidef_of_convex {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (hconv : ConvexOn ℝ Set.univ φ) (z : EuclideanSpace ℝ (Fin d)) :
    (gaussHessMat φ z).PosSemidef := by
  rw [posSemidef_iff_isHermitian_and_quad]
  refine ⟨gaussHessMat_isHermitian φ z, fun u => ?_⟩
  rw [inner_matApply_gaussHessMat hφ z u u]
  exact gaussHessBilin_nonneg_of_convex hφ hconv z u

lemma gaussHessMat_trace_eq {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : HasPolyGrowth φ) (z : EuclideanSpace ℝ (Fin d)) :
    (gaussHessMat φ z).trace =
      ∫ w, φ (z + w) * (‖w‖ ^ 2 - (d : ℝ)) ∂stdGauss d := by
  rw [Matrix.trace]
  simp only [Matrix.diag_apply, gaussHessMat, Matrix.of_apply]
  unfold gaussHessBilin
  rw [← integral_finsetSum Finset.univ fun i _ => integrable_gaussHessBilin_integrand hφ z _ _]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  dsimp only
  have h1 : ∀ i : Fin d,
      inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w -
        inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single i (1 : ℝ)) =
        w i ^ 2 - 1 := fun i => by
    simp [EuclideanSpace.inner_single_left, sq]
  simp_rw [h1, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]
  congr 2
  rw [EuclideanSpace.norm_sq_eq]
  refine Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]

/-- Vanishing Gaussian mollification of a globally `K`-Lipschitz function `l`:
`l_ε(x) = E[l(x + ε Z)]` is `C^∞`, `K`-Lipschitz, preserves convexity, and satisfies `|l_ε - l| ≤ ε K √d`. -/
noncomputable def gaussMollify (l : EuclideanSpace ℝ (Fin d) → ℝ) (ε : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ z, l (x + ε • z) ∂stdGauss d

noncomputable def gaussMollifyGrad (l : EuclideanSpace ℝ (Fin d) → ℝ) (ε : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ε⁻¹ • ∫ z, l (x + ε • z) • z ∂stdGauss d

lemma gaussMollify_eq_gaussSmooth (l : EuclideanSpace ℝ (Fin d) → ℝ) {ε : ℝ} (hε : ε ≠ 0)
    (x : EuclideanSpace ℝ (Fin d)) :
    gaussMollify l ε x = gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • x) := by
  dsimp [gaussMollify, gaussSmooth]
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  dsimp only
  rw [smul_add, smul_smul, mul_inv_cancel₀ hε, one_smul]

lemma gaussMollifyGrad_eq_gaussGrad (l : EuclideanSpace ℝ (Fin d) → ℝ) {ε : ℝ} (hε : ε ≠ 0)
    (x : EuclideanSpace ℝ (Fin d)) :
    gaussMollifyGrad l ε x = ε⁻¹ • gaussGrad (fun y => l (ε • y)) (ε⁻¹ • x) := by
  dsimp [gaussMollifyGrad, gaussGrad]
  congr 1
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  dsimp only
  rw [smul_add, smul_smul, mul_inv_cancel₀ hε, one_smul]

lemma hasPolyGrowth_comp_smul {l : EuclideanSpace ℝ (Fin d) → ℝ} (hl : HasPolyGrowth l)
    {ε : ℝ} (hε : |ε| ≤ 1) :
    HasPolyGrowth (fun y => l (ε • y)) := by
  obtain ⟨hmeas, C, k, hC, hbd⟩ := hl
  have hcont : Continuous (fun y : EuclideanSpace ℝ (Fin d) => ε • y) := by fun_prop
  refine ⟨hmeas.comp hcont.measurable, C, k, hC, fun y => ?_⟩
  calc |l (ε • y)| ≤ C * (1 + ‖ε • y‖) ^ k := hbd _
    _ ≤ C * (1 + ‖y‖) ^ k := by
        refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ k) hC
        rw [norm_smul, Real.norm_eq_abs]; nlinarith [norm_nonneg y]

lemma hasFDerivAt_gaussMollify {l : EuclideanSpace ℝ (Fin d) → ℝ} (hl : HasPolyGrowth l)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (gaussMollify l ε) (innerSL ℝ (gaussMollifyGrad l ε x)) x := by
  have hsp := hasPolyGrowth_comp_smul hl (by rw [abs_of_pos hε0]; exact hε1)
  have h1 := hasFDerivAt_gaussSmooth hsp (ε⁻¹ • x)
  have hlin : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => ε⁻¹ • y)
      (ε⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x :=
    (hasFDerivAt_id x).const_smul ε⁻¹
  have hcomp := h1.comp x hlin
  have hrew : gaussMollify l ε = gaussSmooth (fun y => l (ε • y)) ∘ fun y => ε⁻¹ • y :=
    funext (gaussMollify_eq_gaussSmooth l hε0.ne')
  rw [hrew]
  convert hcomp using 1
  ext y
  simp only [ContinuousLinearMap.comp_apply, _root_.smul_apply, ContinuousLinearMap.id_apply,
    innerSL_apply_apply, gaussMollifyGrad_eq_gaussGrad l hε0.ne' x, inner_smul_left,
    inner_smul_right, RCLike.conj_to_real]

lemma continuous_gaussMollifyGrad {l : EuclideanSpace ℝ (Fin d) → ℝ} (hl : HasPolyGrowth l)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) :
    Continuous (gaussMollifyGrad l ε) := by
  have hsp := hasPolyGrowth_comp_smul hl (by rw [abs_of_pos hε0]; exact hε1)
  have hi : ∀ i : Fin d, Continuous (fun x => gaussMollifyGrad l ε x i) := fun i => by
    have hcomp : (fun x => gaussMollifyGrad l ε x i) =
        fun x => ε⁻¹ * inner ℝ (gaussGrad (fun y => l (ε • y)) (ε⁻¹ • x)) (EuclideanSpace.single i 1) := by
      funext x
      rw [gaussMollifyGrad_eq_gaussGrad l hε0.ne' x]
      simp [EuclideanSpace.inner_single_right]
    rw [hcomp]
    refine continuous_const.mul ?_
    have hdiff : Continuous (fun z => inner ℝ (gaussGrad (fun y => l (ε • y)) z) (EuclideanSpace.single i 1)) :=
      continuous_iff_continuousAt.mpr fun z =>
        (hasFDerivAt_gaussGrad_inner hsp z (EuclideanSpace.single i 1)).continuousAt
    exact hdiff.comp (by fun_prop)
  exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp (continuous_pi hi)

lemma gaussMollify_lipschitz {l : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (x y : EuclideanSpace ℝ (Fin d)) :
    |gaussMollify l ε x - gaussMollify l ε y| ≤ K * ‖x - y‖ := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hint : ∀ a, Integrable (fun z => l (a + ε • z)) (stdGauss d) := fun a => by
    refine (integrable_hasPolyGrowth_shift hsp (ε⁻¹ • a)).congr (Filter.Eventually.of_forall fun z => ?_)
    dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ hε0.ne', one_smul]
  dsimp [gaussMollify]
  rw [← integral_sub (hint x) (hint y)]
  calc |∫ z, (l (x + ε • z) - l (y + ε • z)) ∂stdGauss d|
      ≤ ∫ z, |l (x + ε • z) - l (y + ε • z)| ∂stdGauss d := abs_integral_le_integral_abs
    _ ≤ ∫ _z, (K * ‖x - y‖) ∂stdGauss d := integral_mono_of_nonneg
        (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
        (Filter.Eventually.of_forall fun z => by
          have h1 := hlip (x + ε • z) (y + ε • z)
          simpa [add_sub_add_right_eq_sub] using h1)
    _ = K * ‖x - y‖ := by rw [integral_const, probReal_univ, one_smul]

lemma norm_gaussMollifyGrad_le {l : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖) {ε : ℝ} (hε0 : 0 < ε)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖gaussMollifyGrad l ε x‖ ≤ K := by
  have hlip_s : ∀ a b, |l (ε • a) - l (ε • b)| ≤ (K * ε) * ‖a - b‖ := fun a b => by
    calc |l (ε • a) - l (ε • b)| ≤ K * ‖ε • a - ε • b‖ := hlip _ _
      _ = K * (ε * ‖a - b‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hε0]
      _ = (K * ε) * ‖a - b‖ := by ring
  rw [gaussMollifyGrad_eq_gaussGrad l hε0.ne' x, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hε0)]
  calc ε⁻¹ * ‖gaussGrad (fun y => l (ε • y)) (ε⁻¹ • x)‖
      ≤ ε⁻¹ * (K * ε) := mul_le_mul_of_nonneg_left
          (norm_gaussGrad_le_of_lipschitz (mul_nonneg hK hε0.le) hlip_s _) (by positivity)
    _ = K := by field_simp [hε0.ne']

lemma gaussMollify_unif_dist {l : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (x : EuclideanSpace ℝ (Fin d)) :
    |gaussMollify l ε x - l x| ≤ ε * K * Real.sqrt d := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hint : Integrable (fun z => l (x + ε • z)) (stdGauss d) := by
    refine (integrable_hasPolyGrowth_shift hsp (ε⁻¹ • x)).congr (Filter.Eventually.of_forall fun z => ?_)
    dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ hε0.ne', one_smul]
  have hrew : gaussMollify l ε x - l x = ∫ z, (l (x + ε • z) - l x) ∂stdGauss d := by
    dsimp [gaussMollify]
    rw [integral_sub hint (integrable_const _), integral_const, probReal_univ, one_smul]
  rw [hrew]
  have hnorm_int : Integrable (fun z : EuclideanSpace ℝ (Fin d) => ‖z‖) (stdGauss d) := by
    simpa using stdGauss_integrable_norm_pow d 1
  calc |∫ z, (l (x + ε • z) - l x) ∂stdGauss d|
      ≤ ∫ z, |l (x + ε • z) - l x| ∂stdGauss d := abs_integral_le_integral_abs
    _ ≤ ∫ z, (ε * K) * ‖z‖ ∂stdGauss d := integral_mono_of_nonneg
        (Filter.Eventually.of_forall fun _ => abs_nonneg _) (hnorm_int.const_mul _)
        (Filter.Eventually.of_forall fun z => by
          have h1 := hlip (x + ε • z) x
          rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hε0] at h1
          linarith)
    _ = ε * K * ∫ z, ‖z‖ ∂stdGauss d := by rw [integral_const_mul]
    _ ≤ ε * K * Real.sqrt d := mul_le_mul_of_nonneg_left (stdGauss_integral_norm_le d) (by positivity)

lemma gaussMollify_convexOn {l : EuclideanSpace ℝ (Fin d) → ℝ}
    (hl : HasPolyGrowth l) (hconv : ConvexOn ℝ Set.univ l) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) :
    ConvexOn ℝ Set.univ (gaussMollify l ε) := by
  have hsp := hasPolyGrowth_comp_smul hl (by rw [abs_of_pos hε0]; exact hε1)
  have hconv_s : ConvexOn ℝ Set.univ (fun y => l (ε • y)) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    dsimp only
    have hsm : ε • (a • x + b • y) = a • (ε • x) + b • (ε • y) := by
      rw [smul_add, smul_comm ε a x, smul_comm ε b y]
    rw [hsm]
    exact hconv.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
  have hc := gaussSmooth_convexOn hsp hconv_s
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  rw [gaussMollify_eq_gaussSmooth l hε0.ne', gaussMollify_eq_gaussSmooth l hε0.ne',
    gaussMollify_eq_gaussSmooth l hε0.ne']
  have hsm : ε⁻¹ • (a • x + b • y) = a • (ε⁻¹ • x) + b • (ε⁻¹ • y) := by
    rw [smul_add, smul_comm ε⁻¹ a x, smul_comm ε⁻¹ b y]
  rw [hsm]
  exact hc.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab

/-- Single-step directional Gaussian IBP bound (Section 6.2):
if `l` is globally `K`-Lipschitz and has directional Lipschitz constant `K_u` along `u`,
then `|gaussHessBilin l 0 u u| ≤ K_u * ‖u‖`. -/
theorem gaussHessBilin_le_of_dir_lipschitz {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K Ku : ℝ} (hK : 0 ≤ K) (hKu : 0 ≤ Ku)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    (u : EuclideanSpace ℝ (Fin d))
    (hdir : ∀ x (t : ℝ), |l (x + t • u) - l x| ≤ Ku * |t|) :
    |gaussHessBilin l 0 u u| ≤ Ku * ‖u‖ := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
  have hε_pos : ∀ n, 0 < ε n := fun n => by dsimp [ε]; positivity
  have hε_le1 : ∀ n, ε n ≤ 1 := fun n => by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
  have hstep : ∀ n : ℕ, |gaussHessBilin (gaussMollify l (ε n)) 0 u u| ≤ Ku * ‖u‖ := fun n => by
    have hmn_lip : ∀ x y, |gaussMollify l (ε n) x - gaussMollify l (ε n) y| ≤ K * ‖x - y‖ :=
      gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n)
    have hmn_poly := hasPolyGrowth_of_lipschitz hK hmn_lip
    have hg_cont := continuous_gaussMollifyGrad hl_poly (hε_pos n) (hε_le1 n)
    have hg_poly : HasPolyGrowth (fun x => ‖gaussMollifyGrad l (ε n) x‖) :=
      ⟨hg_cont.norm.measurable, K, 0, hK, fun x => by
        rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]
        exact norm_gaussMollifyGrad_le hK hlip (hε_pos n) x⟩
    have hibp := gaussHessBilin_eq_integral_fderiv hmn_poly hg_cont hg_poly
      (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) 0 u u
    simp only [zero_add] at hibp
    rw [hibp]
    -- Bound `|⟨∇ l_{ε_n}(w), u⟩| ≤ Ku` via directional difference quotient of `l_{ε_n}`!
    have hdir_g : ∀ w : EuclideanSpace ℝ (Fin d), |inner ℝ (gaussMollifyGrad l (ε n) w) u| ≤ Ku := fun w => by
      have hder : HasDerivAt (fun t : ℝ => gaussMollify l (ε n) (w + t • u))
          (inner ℝ (gaussMollifyGrad l (ε n) w) u) 0 := by
        have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos (hε_pos n)]; exact hε_le1 n)
        have hline := hasDerivAt_gaussSmooth_line hsp ((ε n)⁻¹ • w) u 0
        have hlin : HasDerivAt (fun t : ℝ => (ε n)⁻¹ * t) (ε n)⁻¹ (0 : ℝ) := by
          simpa using (hasDerivAt_id (0 : ℝ)).const_mul (ε n)⁻¹
        have hc := (by simpa using hline : HasDerivAt (fun s => gaussSmooth (fun y => l (ε n • y))
            ((ε n)⁻¹ • w + s • u)) _ ((ε n)⁻¹ * (0 : ℝ))).comp (0 : ℝ) hlin
        have hfun : (fun s => gaussSmooth (fun y => l (ε n • y)) ((ε n)⁻¹ • w + s • u)) ∘
            (fun t : ℝ => (ε n)⁻¹ * t) = fun t : ℝ => gaussMollify l (ε n) (w + t • u) := by
          funext t
          simp only [Function.comp_def, gaussMollify_eq_gaussSmooth l (hε_pos n).ne']
          congr 1; rw [smul_add, smul_smul]
        rw [hfun] at hc
        refine hc.congr_deriv ?_
        rw [gaussMollifyGrad_eq_gaussGrad l (hε_pos n).ne' w, inner_smul_left, RCLike.conj_to_real]
        simp [mul_comm]
      have hdiff_le : ∀ t : ℝ, |gaussMollify l (ε n) (w + t • u) - gaussMollify l (ε n) w| ≤ Ku * |t| := fun t => by
        have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos (hε_pos n)]; exact hε_le1 n)
        have hint : ∀ a, Integrable (fun z => l (a + ε n • z)) (stdGauss d) := fun a => by
          refine (integrable_hasPolyGrowth_shift hsp ((ε n)⁻¹ • a)).congr (Filter.Eventually.of_forall fun z => ?_)
          dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ (hε_pos n).ne', one_smul]
        dsimp [gaussMollify]
        rw [← integral_sub (hint (w + t • u)) (hint w)]
        calc |∫ z, (l (w + t • u + ε n • z) - l (w + ε n • z)) ∂stdGauss d|
            ≤ ∫ z, |l (w + t • u + ε n • z) - l (w + ε n • z)| ∂stdGauss d := abs_integral_le_integral_abs
          _ ≤ ∫ _z, (Ku * |t|) ∂stdGauss d := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
              (Filter.Eventually.of_forall fun z => by
                dsimp only
                have hadd : w + t • u + ε n • z = (w + ε n • z) + t • u := by abel
                rw [hadd]; exact hdir (w + ε n • z) t)
          _ = Ku * |t| := by rw [integral_const, probReal_univ, one_smul]
      have htend : Tendsto (fun m : ℕ => (gaussMollify l (ε n) (w + ((m : ℝ) + 1)⁻¹ • u) - gaussMollify l (ε n) w) /
          ((m : ℝ) + 1)⁻¹) atTop (nhds (inner ℝ (gaussMollifyGrad l (ε n) w) u)) := by
        have hslope := hder.tendsto_slope_zero_right
        have hseq : Tendsto (fun m : ℕ => ((m : ℝ) + 1)⁻¹) atTop (nhdsWithin 0 (Set.Ioi 0)) := by
          refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_
            (Filter.Eventually.of_forall fun m => by simp [Set.mem_Ioi]; positivity)
          exact tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
        have hc := hslope.comp hseq
        refine hc.congr fun m => ?_
        simp [mul_comm]
      refine le_of_tendsto htend.abs (Filter.Eventually.of_forall fun m => ?_)
      have hm_pos : (0 : ℝ) < ((m : ℝ) + 1)⁻¹ := by positivity
      rw [abs_div, abs_of_pos hm_pos, div_le_iff₀ hm_pos]
      have h1 := hdiff_le ((m : ℝ) + 1)⁻¹
      rwa [abs_of_pos hm_pos] at h1
    have hint_abs : Integrable (fun w : EuclideanSpace ℝ (Fin d) => |inner ℝ u w|) (stdGauss d) := by
      refine Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul ‖u‖)
        (continuous_abs.measurable.comp (innerSL ℝ u).continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_abs, pow_one]
      calc |inner ℝ u w| ≤ ‖u‖ * ‖w‖ := abs_real_inner_le_norm u w
        _ ≤ ‖u‖ * (1 + ‖w‖) := by nlinarith [norm_nonneg u]
    calc |∫ w, inner ℝ (gaussMollifyGrad l (ε n) w) u * inner ℝ u w ∂stdGauss d|
        ≤ ∫ w, |inner ℝ (gaussMollifyGrad l (ε n) w) u * inner ℝ u w| ∂stdGauss d :=
          abs_integral_le_integral_abs
      _ ≤ ∫ w, Ku * |inner ℝ u w| ∂stdGauss d := integral_mono_of_nonneg
          (Filter.Eventually.of_forall fun _ => abs_nonneg _) (hint_abs.const_mul Ku)
          (Filter.Eventually.of_forall fun w => by
            dsimp only; rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hdir_g w) (abs_nonneg _))
      _ = Ku * ∫ w, |inner ℝ u w| ∂stdGauss d := integral_const_mul _ _
      _ ≤ Ku * ‖u‖ := mul_le_mul_of_nonneg_left (stdGauss_integral_abs_inner_le u) hKu
  -- Pass `n → ∞` via dominated convergence on `gaussHessBilin`!
  have htend : Tendsto (fun n => gaussHessBilin (gaussMollify l (ε n)) 0 u u) atTop
      (nhds (gaussHessBilin l 0 u u)) := by
    unfold gaussHessBilin
    simp only [zero_add]
    obtain ⟨hlm, Cl, kl, hCl, hlb⟩ := hl_poly
    let C0 := K * Real.sqrt d
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (|l w| + C0) * |inner ℝ u w * inner ℝ u w - inner ℝ u u|) (stdGauss d) := by
      refine Integrable.mono'
        ((integrable_pow_one_add_norm d (kl + 2)).const_mul ((Cl + C0) * (2 * ‖u‖ * ‖u‖)))
        (((continuous_abs.measurable.comp hlm).add measurable_const).mul
          (continuous_abs.measurable.comp
            (((innerSL ℝ u).continuous.mul (innerSL ℝ u).continuous).sub continuous_const).measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
      have h1 : |l w| + C0 ≤ (Cl + C0) * (1 + ‖w‖) ^ kl := by
        have hge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kl := one_le_pow₀ (by linarith [norm_nonneg w])
        have hC0 : 0 ≤ C0 := by positivity
        nlinarith [hlb w]
      have h2 : |inner ℝ u w * inner ℝ u w - inner ℝ u u| ≤ (2 * ‖u‖ * ‖u‖) * (1 + ‖w‖) ^ 2 := by
        calc |inner ℝ u w * inner ℝ u w - inner ℝ u u|
            ≤ |inner ℝ u w * inner ℝ u w| + |inner ℝ u u| := abs_sub _ _
          _ ≤ (‖u‖ * ‖w‖) * (‖u‖ * ‖w‖) + ‖u‖ * ‖u‖ := by
              rw [abs_mul]
              exact add_le_add (mul_le_mul (abs_real_inner_le_norm u w) (abs_real_inner_le_norm u w)
                (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm u u)
          _ ≤ (2 * ‖u‖ * ‖u‖) * (1 + ‖w‖) ^ 2 := by
              have hnn : 0 ≤ ‖u‖ * ‖u‖ := by positivity
              nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
      rw [pow_add]
      linarith [mul_le_mul h1 h2 (abs_nonneg _) (by positivity)]
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (|l w| + C0) * |inner ℝ u w * inner ℝ u w - inner ℝ u u|)
      (fun n => ((hasPolyGrowth_of_lipschitz hK (gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n))).1.mul
        (((innerSL ℝ u).continuous.mul (innerSL ℝ u).continuous).sub continuous_const).measurable).aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul]
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have h1 := gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) w
        have h2 : |gaussMollify l (ε n) w| ≤ |l w| + ε n * C0 := by
          dsimp [C0]; linarith [abs_sub_abs_le_abs_sub (gaussMollify l (ε n) w) (l w)]
        nlinarith [hε_le1 n, show 0 ≤ C0 by positivity])
      (Filter.Eventually.of_forall fun w => by
        have hlim : Tendsto (fun n => gaussMollify l (ε n) w) atTop (nhds (l w)) := by
          rw [Metric.tendsto_atTop]
          intro δ hδ
          obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
          refine ⟨N, fun n hn' => ?_⟩
          rw [Real.dist_eq]
          refine lt_of_le_of_lt (gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) w) ?_
          have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hδ).mp h2
          dsimp [ε, C0]
          rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]
          linarith
        exact hlim.mul_const _)
  exact le_of_tendsto htend.abs (Filter.Eventually.of_forall hstep)

/-- Section 6.2 key bound: for `K`-Lipschitz `φ`, symmetric PD `S`, and `l(w) = φ(μ + S⁻¹ w)`,
`vᵀ S M S v ≤ K ‖v‖ ‖S v‖`. -/
theorem quad_S_gaussHessMat_S_le {φ : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hφ_lip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖)
    {S : Matrix (Fin d) (Fin d) ℝ} (hS : S.PosDef)
    (μ v : EuclideanSpace ℝ (Fin d)) :
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => φ (μ + matApply S⁻¹ w)
    |inner ℝ v (matApply (S * gaussHessMat l 0 * S) v)| ≤ K * ‖v‖ * ‖matApply S v‖ := by
  intro l
  have hl_lip : ∀ x y, |l x - l y| ≤ (K * matOpNorm S⁻¹) * ‖x - y‖ := fun x y => by
    dsimp [l]
    calc |φ (μ + matApply S⁻¹ x) - φ (μ + matApply S⁻¹ y)|
        ≤ K * ‖(μ + matApply S⁻¹ x) - (μ + matApply S⁻¹ y)‖ := hφ_lip _ _
      _ = K * ‖matApply S⁻¹ (x - y)‖ := by rw [add_sub_add_left_eq_sub, matApply_sub]
      _ ≤ K * (matOpNorm S⁻¹ * ‖x - y‖) := mul_le_mul_of_nonneg_left (norm_matApply_le S⁻¹ _) hK
      _ = (K * matOpNorm S⁻¹) * ‖x - y‖ := by ring
  have hl_poly := hasPolyGrowth_of_lipschitz (mul_nonneg hK (matOpNorm_nonneg S⁻¹)) hl_lip
  let u := matApply S v
  have hSu : matApply S⁻¹ u = v := by
    dsimp [u]; rw [← matApply_mul, posDef_inv_mul_self hS, matApply_one]
  have hquad : inner ℝ v (matApply (S * gaussHessMat l 0 * S) v) = gaussHessBilin l 0 u u := by
    rw [Matrix.mul_assoc, matApply_mul, inner_matApply_symm hS.1, matApply_mul]
    exact inner_matApply_gaussHessMat hl_poly 0 u u
  rw [hquad]
  refine gaussHessBilin_le_of_dir_lipschitz (mul_nonneg hK (matOpNorm_nonneg S⁻¹))
    (mul_nonneg hK (norm_nonneg v)) hl_lip u (fun x t => ?_)
  dsimp [l]
  have hstep : μ + matApply S⁻¹ (x + t • u) - (μ + matApply S⁻¹ x) = t • v := by
    rw [add_sub_add_left_eq_sub, matApply_add, matApply_smul, hSu, add_sub_cancel_left]
  calc |φ (μ + matApply S⁻¹ (x + t • u)) - φ (μ + matApply S⁻¹ x)|
      ≤ K * ‖(μ + matApply S⁻¹ (x + t • u)) - (μ + matApply S⁻¹ x)‖ := hφ_lip _ _
    _ = K * ‖t • v‖ := by rw [hstep]
    _ = K * ‖v‖ * |t| := by rw [norm_smul, Real.norm_eq_abs]; ring

end GaussHessMatrix

/-! ### Part 2: Cauchy–Schwarz Tail, Nonneg-Mean Gradient/Hessian Bounds, and Sub-Exponential Moments -/
section GaussianTailMoments

variable {d : ℕ}

/-- Elementary 10-line AM-GM Cauchy–Schwarz bound for an indicator integral:
`∫ x, A.indicator f x ∂μ ≤ √((∫ x, f x ^ 2 ∂μ) * (μ A).toReal)` for `f ≥ 0`. -/
lemma integral_indicator_le_sqrt_mul {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} {A : Set Ω}
    (hf_meas : Measurable f) (hf_nn : ∀ x, 0 ≤ f x)
    (hf2_int : Integrable (fun x => f x ^ 2) μ) (hA : MeasurableSet A) :
    ∫ x, A.indicator f x ∂μ ≤ Real.sqrt ((∫ x, f x ^ 2 ∂μ) * (μ A).toReal) := by
  have hint_ind : Integrable (A.indicator f) μ := by
    refine Integrable.mono' (hf2_int.add (integrable_const (1 : ℝ)))
      (hf_meas.indicator hA).aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs]
    dsimp only [Pi.add_apply]
    by_cases hx : x ∈ A
    · simp only [Set.indicator, hx, ↓reduceIte, abs_of_nonneg (hf_nn x)]
      nlinarith [sq_nonneg (f x - 1)]
    · simp only [Set.indicator, hx, ↓reduceIte, abs_zero]
      linarith [sq_nonneg (f x)]
  have hI2_nn : 0 ≤ ∫ x, f x ^ 2 ∂μ :=
    integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by dsimp only [Pi.zero_apply]; exact sq_nonneg _)
  have hP_nn : 0 ≤ (μ A).toReal := ENNReal.toReal_nonneg
  have hamgm : ∀ t : ℝ, 0 < t →
      ∫ x, A.indicator f x ∂μ ≤ (t / 2) * (∫ x, f x ^ 2 ∂μ) + (1 / (2 * t)) * (μ A).toReal := fun t ht => by
    have hpt : ∀ x, A.indicator f x ≤ (t / 2) * f x ^ 2 + (1 / (2 * t)) * A.indicator (fun _ => (1 : ℝ)) x := fun x => by
      by_cases hx : x ∈ A
      · simp only [Set.indicator, hx, ↓reduceIte, mul_one]
        have hsq : 0 ≤ (Real.sqrt t * f x - 1 / Real.sqrt t) ^ 2 := sq_nonneg _
        have hst : Real.sqrt t ^ 2 = t := Real.sq_sqrt ht.le
        have hst_ne : Real.sqrt t ≠ 0 := (Real.sqrt_pos.mpr ht).ne'
        have hexp : (Real.sqrt t * f x - 1 / Real.sqrt t) ^ 2 =
            t * f x ^ 2 - 2 * f x + 1 / t := by
          have : Real.sqrt t * f x * (1 / Real.sqrt t) = f x := by field_simp [hst_ne]
          calc (Real.sqrt t * f x - 1 / Real.sqrt t) ^ 2
              = Real.sqrt t ^ 2 * f x ^ 2 - 2 * (Real.sqrt t * f x * (1 / Real.sqrt t)) + 1 / Real.sqrt t ^ 2 := by ring
            _ = t * f x ^ 2 - 2 * f x + 1 / t := by rw [hst, this]
        have h2t : 1 / (2 * t) = (1 / t) / 2 := by ring
        linarith
      · simp only [Set.indicator, hx, ↓reduceIte, mul_zero, add_zero]
        exact mul_nonneg (by positivity) (sq_nonneg _)
    have hint1 : Integrable (A.indicator fun _ : Ω => (1 : ℝ)) μ := (integrable_const (1 : ℝ)).indicator hA
    calc ∫ x, A.indicator f x ∂μ
        ≤ ∫ x, ((t / 2) * f x ^ 2 + (1 / (2 * t)) * A.indicator (fun _ => (1 : ℝ)) x) ∂μ :=
          integral_mono hint_ind ((hf2_int.const_mul _).add (hint1.const_mul _)) hpt
      _ = (t / 2) * (∫ x, f x ^ 2 ∂μ) + (1 / (2 * t)) * (∫ x, A.indicator (fun _ => (1 : ℝ)) x ∂μ) := by
          rw [integral_add (hf2_int.const_mul _) (hint1.const_mul _), integral_const_mul, integral_const_mul]
      _ = (t / 2) * (∫ x, f x ^ 2 ∂μ) + (1 / (2 * t)) * (μ A).toReal := by
          rw [integral_indicator_const (1 : ℝ) hA]; simp [Measure.real]
  by_cases hprod : (∫ x, f x ^ 2 ∂μ) * (μ A).toReal = 0
  · rw [hprod, Real.sqrt_zero]
    rcases mul_eq_zero.mp hprod with h0 | h0
    · by_contra hgt
      push Not at hgt
      let t := ((μ A).toReal + 1) / (∫ x, A.indicator f x ∂μ)
      have h1 := hamgm t (by positivity)
      rw [h0, mul_zero, zero_add] at h1
      have h2 : 1 / (2 * t) * (μ A).toReal = ((μ A).toReal / ((μ A).toReal + 1)) * (∫ x, A.indicator f x ∂μ) / 2 := by
        dsimp [t]; field_simp [(by linarith : ∫ x, A.indicator f x ∂μ ≠ 0), (by positivity : (μ A).toReal + 1 ≠ 0)]
      have hfrac : (μ A).toReal / ((μ A).toReal + 1) ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
      nlinarith
    · by_contra hgt
      push Not at hgt
      let t := (∫ x, A.indicator f x ∂μ) / ((∫ x, f x ^ 2 ∂μ) + 1)
      have h1 := hamgm t (by positivity)
      rw [h0, mul_zero, add_zero] at h1
      have h2 : t / 2 * (∫ x, f x ^ 2 ∂μ) = ((∫ x, f x ^ 2 ∂μ) / ((∫ x, f x ^ 2 ∂μ) + 1)) * (∫ x, A.indicator f x ∂μ) / 2 := by
        dsimp [t]; field_simp [(by positivity : (∫ x, f x ^ 2 ∂μ) + 1 ≠ 0)]
      have hfrac : (∫ x, f x ^ 2 ∂μ) / ((∫ x, f x ^ 2 ∂μ) + 1) ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
      nlinarith
  · have hI2_pos : 0 < ∫ x, f x ^ 2 ∂μ := lt_of_le_of_ne hI2_nn (fun h => hprod (by rw [← h, zero_mul]))
    have hP_pos : 0 < (μ A).toReal := lt_of_le_of_ne hP_nn (fun h => hprod (by rw [← h, mul_zero]))
    let t := Real.sqrt ((μ A).toReal / ∫ x, f x ^ 2 ∂μ)
    have ht_pos : 0 < t := Real.sqrt_pos.mpr (div_pos hP_pos hI2_pos)
    have h1 := hamgm t ht_pos
    have hsimp : (t / 2) * (∫ x, f x ^ 2 ∂μ) + (1 / (2 * t)) * (μ A).toReal =
        Real.sqrt ((∫ x, f x ^ 2 ∂μ) * (μ A).toReal) := by
      have ht_eq : t = Real.sqrt (μ A).toReal / Real.sqrt (∫ x, f x ^ 2 ∂μ) := Real.sqrt_div hP_nn _
      have hsI : Real.sqrt (∫ x, f x ^ 2 ∂μ) ^ 2 = ∫ x, f x ^ 2 ∂μ := Real.sq_sqrt hI2_nn
      have hsP : Real.sqrt (μ A).toReal ^ 2 = (μ A).toReal := Real.sq_sqrt hP_nn
      have hsI_ne : Real.sqrt (∫ x, f x ^ 2 ∂μ) ≠ 0 := (Real.sqrt_pos.mpr hI2_pos).ne'
      have hsP_ne : Real.sqrt (μ A).toReal ≠ 0 := (Real.sqrt_pos.mpr hP_pos).ne'
      rw [Real.sqrt_mul hI2_nn, ht_eq]
      field_simp [hsI_ne, hsP_ne]
      nlinarith [hsI, hsP]
    linarith

/-- Explicit 1D standard-normal even moment bound: for `‖u‖ ≤ 1`,
`E[exp(⟨u, W⟩² / 4)] ≤ 2` and `E[⟨u, W⟩^{2k}] ≤ 2 * k! * 4^k`. -/
lemma stdGauss_integral_exp_quarter_inner_sq_le {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) :
    Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp ((inner ℝ u w) ^ 2 / 4)) (stdGauss d) ∧
    ∫ w, Real.exp ((inner ℝ u w) ^ 2 / 4) ∂stdGauss d ≤ 2 := by
  by_cases hu0 : u = 0
  · subst hu0
    refine ⟨by simp, by simp [integral_const, probReal_univ]⟩
  · have hun_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu0
    let e : EuclideanSpace ℝ (Fin d) := ‖u‖⁻¹ • u
    have he : ‖e‖ = 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hun_pos), inv_mul_cancel₀ hun_pos.ne']
    have hmap := stdGauss_map_inner_unit he
    have heq_1d : Integrable (fun t : ℝ => Real.exp (t ^ 2 / 4)) (gaussianReal 0 1) ∧
        ∫ t, Real.exp (t ^ 2 / 4) ∂gaussianReal 0 1 ≤ 2 := by
      -- Pull back from `stdGauss 1` via coordinate 0!
      let e0 : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 1
      have he0 : ‖e0‖ = 1 := by simp [e0]
      have hm0 := stdGauss_map_inner_unit he0
      have hint1 := stdGauss_integrable_exp_quarter_norm_sq 1
      have hval1 := stdGauss_integral_exp_quarter_norm_sq 1
      have hcoord : ∀ w : EuclideanSpace ℝ (Fin 1), (inner ℝ e0 w) ^ 2 = ‖w‖ ^ 2 := fun w => by
        rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_one, Real.norm_eq_abs, sq_abs]
        simp [e0, EuclideanSpace.inner_single_left]
      have hmeas_e : Measurable (fun t : ℝ => Real.exp (t ^ 2 / 4)) :=
        Real.continuous_exp.measurable.comp ((continuous_id.pow 2).div_const 4).measurable
      have hm0_meas : Measurable (fun w : EuclideanSpace ℝ (Fin 1) => inner ℝ e0 w) :=
        (innerSL ℝ e0).continuous.measurable
      have hint_g : Integrable (fun t : ℝ => Real.exp (t ^ 2 / 4)) (gaussianReal 0 1) := by
        rw [← hm0]
        refine (MeasureTheory.integrable_map_measure hmeas_e.aestronglyMeasurable
          hm0_meas.aemeasurable).mpr ?_
        exact hint1.congr (Filter.Eventually.of_forall fun w => by
          dsimp only [Function.comp_def]; rw [hcoord w])
      refine ⟨hint_g, ?_⟩
      rw [← hm0, MeasureTheory.integral_map hm0_meas.aemeasurable hmeas_e.aestronglyMeasurable]
      simp_rw [hcoord]
      rw [hval1]
      have h2le : (2 : ℝ) ^ ((1 : ℝ) / 2) ≤ 2 := by
        calc (2 : ℝ) ^ ((1 : ℝ) / 2) ≤ (2 : ℝ) ^ (1 : ℝ) :=
              Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
          _ = 2 := Real.rpow_one 2
      simpa using h2le
    have he_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ e w) :=
      (innerSL ℝ e).continuous.measurable
    have hmeas_e : Measurable (fun t : ℝ => Real.exp (t ^ 2 / 4)) :=
      Real.continuous_exp.measurable.comp ((continuous_id.pow 2).div_const 4).measurable
    have hdom_e : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp ((inner ℝ e w) ^ 2 / 4)) (stdGauss d) :=
      (MeasureTheory.integrable_map_measure hmeas_e.aestronglyMeasurable
        he_meas.aemeasurable).mp (hmap.symm ▸ heq_1d.1)
    have hle_pt : ∀ w : EuclideanSpace ℝ (Fin d), Real.exp ((inner ℝ u w) ^ 2 / 4) ≤
        Real.exp ((inner ℝ e w) ^ 2 / 4) := fun w => by
      refine Real.exp_le_exp.mpr (div_le_div_of_nonneg_right ?_ (by norm_num))
      have hrew : inner ℝ u w = ‖u‖ * inner ℝ e w := by
        dsimp [e]; rw [inner_smul_left, RCLike.conj_to_real]; field_simp [hun_pos.ne']
      rw [hrew, mul_pow]
      exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [norm_nonneg u])
    have hint_u : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp ((inner ℝ u w) ^ 2 / 4)) (stdGauss d) :=
      Integrable.mono' hdom_e
        (Real.continuous_exp.measurable.comp (((innerSL ℝ u).continuous.pow 2).div_const 4).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]; exact hle_pt w)
    refine ⟨hint_u, ?_⟩
    calc ∫ w, Real.exp ((inner ℝ u w) ^ 2 / 4) ∂stdGauss d
        ≤ ∫ w, Real.exp ((inner ℝ e w) ^ 2 / 4) ∂stdGauss d := integral_mono hint_u hdom_e hle_pt
      _ = ∫ t, Real.exp (t ^ 2 / 4) ∂gaussianReal 0 1 := by
          rw [← hmap, MeasureTheory.integral_map he_meas.aemeasurable hmeas_e.aestronglyMeasurable]
      _ ≤ 2 := heq_1d.2

lemma stdGauss_moment_inner_even_le {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) (k : ℕ) :
    ∫ w, (inner ℝ u w) ^ (2 * k) ∂stdGauss d ≤ 2 * (Nat.factorial k : ℝ) * 4 ^ k := by
  obtain ⟨hint_exp, hexp_le⟩ := stdGauss_integral_exp_quarter_inner_sq_le hu
  have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
      (inner ℝ u w) ^ (2 * k) ≤ ((Nat.factorial k : ℝ) * 4 ^ k) * Real.exp ((inner ℝ u w) ^ 2 / 4) := fun w => by
    have hx_nn : 0 ≤ (inner ℝ u w) ^ 2 / 4 := by positivity
    have hpow := Real.pow_div_factorial_le_exp ((inner ℝ u w) ^ 2 / 4) hx_nn k
    have hmul := mul_le_mul_of_nonneg_left hpow (by positivity : 0 ≤ (Nat.factorial k : ℝ) * 4 ^ k)
    have hfac_ne : (Nat.factorial k : ℝ) ≠ 0 := by positivity
    have hlhs : (Nat.factorial k : ℝ) * 4 ^ k * (((inner ℝ u w) ^ 2 / 4) ^ k / (Nat.factorial k : ℝ)) =
        (inner ℝ u w) ^ (2 * k) := by
      rw [div_pow, pow_mul]; field_simp [hfac_ne]
    linarith
  calc ∫ w, (inner ℝ u w) ^ (2 * k) ∂stdGauss d
      ≤ ∫ w, ((Nat.factorial k : ℝ) * 4 ^ k) * Real.exp ((inner ℝ u w) ^ 2 / 4) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun w => by dsimp only; rw [pow_mul]; exact pow_nonneg (sq_nonneg _) k)
          (hint_exp.const_mul _) (Filter.Eventually.of_forall hpt)
    _ = ((Nat.factorial k : ℝ) * 4 ^ k) * ∫ w, Real.exp ((inner ℝ u w) ^ 2 / 4) ∂stdGauss d :=
        integral_const_mul _ _
    _ ≤ ((Nat.factorial k : ℝ) * 4 ^ k) * 2 := mul_le_mul_of_nonneg_left hexp_le (by positivity)
    _ = 2 * (Nat.factorial k : ℝ) * 4 ^ k := by ring

/-- Sub-exponential moments of `⟨u, W⟩` and `⟨u, W⟩² - 1` for `‖u‖ ≤ 1`, `k ≥ 2` (Section 6.1). -/
lemma stdGauss_moment_inner_sq_sub_one_le {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1)
    {k : ℕ} (hk : 2 ≤ k) :
    ∫ w, |(inner ℝ u w) ^ 2 - 1| ^ k ∂stdGauss d ≤ (Nat.factorial k : ℝ) * 16 ^ k := by
  have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
      |(inner ℝ u w) ^ 2 - 1| ^ k ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := fun w => by
    have habs : |(inner ℝ u w) ^ 2 - 1| ≤ (inner ℝ u w) ^ 2 + 1 := by
      calc |(inner ℝ u w) ^ 2 - 1| ≤ |(inner ℝ u w) ^ 2| + |1| := abs_sub _ _
        _ = (inner ℝ u w) ^ 2 + 1 := by rw [abs_of_nonneg (sq_nonneg _), abs_one]
    have hpow := pow_le_pow_left₀ (abs_nonneg _) habs k
    have hconv : ((inner ℝ u w) ^ 2 + 1) ^ k ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := by
      have hmax : (inner ℝ u w) ^ 2 + 1 ≤ 2 * max ((inner ℝ u w) ^ 2) 1 := by
        linarith [le_max_left ((inner ℝ u w) ^ 2) 1, le_max_right ((inner ℝ u w) ^ 2) 1]
      calc ((inner ℝ u w) ^ 2 + 1) ^ k ≤ (2 * max ((inner ℝ u w) ^ 2) 1) ^ k :=
            pow_le_pow_left₀ (by positivity) hmax k
        _ = 2 ^ k * (max ((inner ℝ u w) ^ 2) 1) ^ k := mul_pow _ _ _
        _ ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            rcases le_total ((inner ℝ u w) ^ 2) 1 with h | h
            · rw [max_eq_right h, one_pow]
              have : 0 ≤ (inner ℝ u w) ^ (2 * k) := by rw [pow_mul]; exact pow_nonneg (sq_nonneg _) k
              linarith
            · rw [max_eq_left h, ← pow_mul]; linarith
    exact le_trans hpow hconv
  have hint_2k : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ u w) ^ (2 * k)) (stdGauss d) := by
    refine Integrable.mono' ((integrable_pow_one_add_norm d (2 * k)).const_mul 1)
      ((innerSL ℝ u).continuous.pow (2 * k)).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, one_mul, abs_pow]
    have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by
      have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 (2 * k)
  calc ∫ w, |(inner ℝ u w) ^ 2 - 1| ^ k ∂stdGauss d
      ≤ ∫ w, 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => pow_nonneg (abs_nonneg _) k)
          ((hint_2k.add (integrable_const 1)).const_mul _) (Filter.Eventually.of_forall hpt)
    _ = 2 ^ k * ((∫ w, (inner ℝ u w) ^ (2 * k) ∂stdGauss d) + 1) := by
        rw [integral_const_mul, integral_add hint_2k (integrable_const 1), integral_const, probReal_univ, one_smul]
    _ ≤ 2 ^ k * (2 * (Nat.factorial k : ℝ) * 4 ^ k + 1) :=
        mul_le_mul_of_nonneg_left (add_le_add (stdGauss_moment_inner_even_le hu k) le_rfl) (by positivity)
    _ ≤ (Nat.factorial k : ℝ) * 16 ^ k := by
        have hfac1 : (1 : ℝ) ≤ (Nat.factorial k : ℝ) := Nat.one_le_cast.mpr (Nat.factorial_pos k)
        have h4pos : (1 : ℝ) ≤ 4 ^ k := one_le_pow₀ (by norm_num)
        have h2ge : (4 : ℝ) ≤ 2 ^ k := by
          have : 2 ^ 2 ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) hk
          exact_mod_cast this
        have h16 : (16 : ℝ) ^ k = 2 ^ k * 2 ^ k * 4 ^ k := by
          rw [show (16 : ℝ) = 2 * 2 * 4 by norm_num, mul_pow, mul_pow]
        rw [h16]
        have h1 : 2 * (Nat.factorial k : ℝ) * 4 ^ k + 1 ≤ 3 * (Nat.factorial k : ℝ) * 4 ^ k := by nlinarith
        have h2 : 3 * (Nat.factorial k : ℝ) * 4 ^ k ≤ 2 ^ k * ((Nat.factorial k : ℝ) * 4 ^ k) := by
          have hnn : 0 ≤ (Nat.factorial k : ℝ) * 4 ^ k := by positivity
          nlinarith
        have h3 : 2 ^ k * (2 * (Nat.factorial k : ℝ) * 4 ^ k + 1) ≤
            2 ^ k * (2 ^ k * ((Nat.factorial k : ℝ) * 4 ^ k)) :=
          mul_le_mul_of_nonneg_left (le_trans h1 h2) (by positivity)
        linarith

lemma stdGauss_moment_inner_le {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1)
    {k : ℕ} (hk : 2 ≤ k) :
    ∫ w, |inner ℝ u w| ^ k ∂stdGauss d ≤ (Nat.factorial k : ℝ) * 16 ^ k := by
  have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
      |inner ℝ u w| ^ k ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := fun w => by
    have h1 : |inner ℝ u w| ≤ (inner ℝ u w) ^ 2 + 1 := by
      nlinarith [sq_nonneg (|inner ℝ u w| - 1), sq_abs (inner ℝ u w)]
    calc |inner ℝ u w| ^ k ≤ ((inner ℝ u w) ^ 2 + 1) ^ k := pow_le_pow_left₀ (abs_nonneg _) h1 k
      _ ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := by
          have hmax : (inner ℝ u w) ^ 2 + 1 ≤ 2 * max ((inner ℝ u w) ^ 2) 1 := by
            linarith [le_max_left ((inner ℝ u w) ^ 2) 1, le_max_right ((inner ℝ u w) ^ 2) 1]
          calc ((inner ℝ u w) ^ 2 + 1) ^ k ≤ (2 * max ((inner ℝ u w) ^ 2) 1) ^ k :=
                pow_le_pow_left₀ (by positivity) hmax k
            _ = 2 ^ k * (max ((inner ℝ u w) ^ 2) 1) ^ k := mul_pow _ _ _
            _ ≤ 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) := by
                refine mul_le_mul_of_nonneg_left ?_ (by positivity)
                rcases le_total ((inner ℝ u w) ^ 2) 1 with h | h
                · rw [max_eq_right h, one_pow]
                  have : 0 ≤ (inner ℝ u w) ^ (2 * k) := by rw [pow_mul]; exact pow_nonneg (sq_nonneg _) k
                  linarith
                · rw [max_eq_left h, ← pow_mul]; linarith
  have hint_2k : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ u w) ^ (2 * k)) (stdGauss d) := by
    refine Integrable.mono' ((integrable_pow_one_add_norm d (2 * k)).const_mul 1)
      ((innerSL ℝ u).continuous.pow (2 * k)).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, one_mul, abs_pow]
    have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by
      have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 (2 * k)
  calc ∫ w, |inner ℝ u w| ^ k ∂stdGauss d
      ≤ ∫ w, 2 ^ k * ((inner ℝ u w) ^ (2 * k) + 1) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => pow_nonneg (abs_nonneg _) k)
          ((hint_2k.add (integrable_const 1)).const_mul _) (Filter.Eventually.of_forall hpt)
    _ = 2 ^ k * ((∫ w, (inner ℝ u w) ^ (2 * k) ∂stdGauss d) + 1) := by
        rw [integral_const_mul, integral_add hint_2k (integrable_const 1), integral_const, probReal_univ, one_smul]
    _ ≤ 2 ^ k * (2 * (Nat.factorial k : ℝ) * 4 ^ k + 1) :=
        mul_le_mul_of_nonneg_left (add_le_add (stdGauss_moment_inner_even_le hu k) le_rfl) (by positivity)
    _ ≤ (Nat.factorial k : ℝ) * 16 ^ k := by
        have hfac1 : (1 : ℝ) ≤ (Nat.factorial k : ℝ) := Nat.one_le_cast.mpr (Nat.factorial_pos k)
        have h4pos : (1 : ℝ) ≤ 4 ^ k := one_le_pow₀ (by norm_num)
        have h2ge : (4 : ℝ) ≤ 2 ^ k := by
          have : 2 ^ 2 ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) hk
          exact_mod_cast this
        have h16 : (16 : ℝ) ^ k = 2 ^ k * 2 ^ k * 4 ^ k := by
          rw [show (16 : ℝ) = 2 * 2 * 4 by norm_num, mul_pow, mul_pow]
        rw [h16]
        have h1 : 2 * (Nat.factorial k : ℝ) * 4 ^ k + 1 ≤ 3 * (Nat.factorial k : ℝ) * 4 ^ k := by nlinarith
        have h2 : 3 * (Nat.factorial k : ℝ) * 4 ^ k ≤ 2 ^ k * ((Nat.factorial k : ℝ) * 4 ^ k) := by
          have hnn : 0 ≤ (Nat.factorial k : ℝ) * 4 ^ k := by positivity
          nlinarith
        have h3 : 2 ^ k * (2 * (Nat.factorial k : ℝ) * 4 ^ k + 1) ≤
            2 ^ k * (2 ^ k * ((Nat.factorial k : ℝ) * 4 ^ k)) :=
          mul_le_mul_of_nonneg_left (le_trans h1 h2) (by positivity)
        linarith

/-- Explicit even moment bound `E[(1 + ‖W‖)^(2m)] ≤ 4^m * (1 + 2 * m! * (4 * (d + 1))^(m + 1))`. -/
lemma stdGauss_integral_one_add_norm_pow_even_le (d m : ℕ) :
    ∫ w, (1 + ‖w‖) ^ (2 * m) ∂stdGauss d ≤
      4 ^ m * (1 + 2 * (Nat.factorial m : ℝ) * (4 * ((d : ℝ) + 1)) ^ (m + 1)) := by
  have hnorm2m : ∫ w, ‖w‖ ^ (2 * m) ∂stdGauss d ≤
      2 * (Nat.factorial m : ℝ) * (4 * ((d : ℝ) + 1)) ^ (m + 1) := by
    by_cases hd0 : d = 0
    · subst hd0
      have h0 : ∀ w : EuclideanSpace ℝ (Fin 0), ‖w‖ = 0 := fun w => by
        rw [EuclideanSpace.norm_eq]; simp
      by_cases hm0 : m = 0
      · subst hm0; simp [integral_const, probReal_univ]; norm_num
      · simp_rw [h0, zero_pow (by omega : 2 * m ≠ 0)]
        rw [integral_zero]; positivity
    · have hd_pos : 0 < d := Nat.pos_of_ne_zero hd0
      have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
          ‖w‖ ^ (2 * m) ≤ (d : ℝ) ^ m * ∑ i : Fin d, w i ^ (2 * m) := fun w => by
        have h2 : ‖w‖ ^ 2 = ∑ i : Fin d, w i ^ 2 := by
          rw [EuclideanSpace.norm_sq_eq]
          exact Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
        have hne : (Finset.univ : Finset (Fin d)).Nonempty :=
          ⟨⟨0, hd_pos⟩, Finset.mem_univ _⟩
        obtain ⟨i0, _, hi0⟩ := Finset.exists_max_image Finset.univ (fun i : Fin d => w i ^ 2) hne
        have hsum_le : ∑ i : Fin d, w i ^ 2 ≤ (d : ℝ) * w i0 ^ 2 := by
          calc ∑ i : Fin d, w i ^ 2 ≤ ∑ _i : Fin d, w i0 ^ 2 := Finset.sum_le_sum fun i hi => hi0 i hi
            _ = (d : ℝ) * w i0 ^ 2 := by simp
        calc ‖w‖ ^ (2 * m) = (‖w‖ ^ 2) ^ m := pow_mul ‖w‖ 2 m
          _ = (∑ i : Fin d, w i ^ 2) ^ m := by rw [h2]
          _ ≤ ((d : ℝ) * w i0 ^ 2) ^ m := pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hsum_le m
          _ = (d : ℝ) ^ m * (w i0 ^ 2) ^ m := mul_pow _ _ _
          _ = (d : ℝ) ^ m * w i0 ^ (2 * m) := by rw [← pow_mul]
          _ ≤ (d : ℝ) ^ m * ∑ i : Fin d, w i ^ (2 * m) := by
              refine mul_le_mul_of_nonneg_left ?_ (by positivity)
              exact Finset.single_le_sum (f := fun i : Fin d => w i ^ (2 * m))
                (fun i _ => by rw [pow_mul]; exact pow_nonneg (sq_nonneg _) m) (Finset.mem_univ i0)
      have hint_i : ∀ i : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) => w i ^ (2 * m)) (stdGauss d) := fun i =>
        Integrable.mono' (stdGauss_integrable_norm_pow d (2 * m))
          ((EuclideanSpace.proj i).continuous.pow (2 * m)).measurable.aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_nonneg (by rw [pow_mul]; exact pow_nonneg (sq_nonneg _) m)]
            have h1 : |w i| ≤ ‖w‖ := PiLp.norm_apply_le w i
            calc w i ^ (2 * m) = (w i ^ 2) ^ m := pow_mul _ 2 m
              _ = (|w i| ^ 2) ^ m := by rw [sq_abs]
              _ = |w i| ^ (2 * m) := (pow_mul _ 2 m).symm
              _ ≤ ‖w‖ ^ (2 * m) := pow_le_pow_left₀ (abs_nonneg _) h1 (2 * m))
      have hmi : ∀ i : Fin d, ∫ w, w i ^ (2 * m) ∂stdGauss d ≤ 2 * (Nat.factorial m : ℝ) * 4 ^ m := fun i => by
        let ei : EuclideanSpace ℝ (Fin d) := EuclideanSpace.single i 1
        have hei : ‖ei‖ ≤ 1 := by simp [ei]
        have h1 := stdGauss_moment_inner_even_le hei m
        have heq : (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ ei w) ^ (2 * m)) = fun w => w i ^ (2 * m) := by
          funext w; simp [ei, EuclideanSpace.inner_single_left]
        rwa [heq] at h1
      calc ∫ w, ‖w‖ ^ (2 * m) ∂stdGauss d
          ≤ ∫ w, (d : ℝ) ^ m * ∑ i : Fin d, w i ^ (2 * m) ∂stdGauss d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => by positivity)
              ((integrable_finsetSum Finset.univ fun i _ => hint_i i).const_mul _)
              (Filter.Eventually.of_forall hpt)
        _ = (d : ℝ) ^ m * ∑ i : Fin d, ∫ w, w i ^ (2 * m) ∂stdGauss d := by
            rw [integral_const_mul, integral_finsetSum Finset.univ fun i _ => hint_i i]
        _ ≤ (d : ℝ) ^ m * ∑ _i : Fin d, (2 * (Nat.factorial m : ℝ) * 4 ^ m) :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hmi i) (by positivity)
        _ = 2 * (Nat.factorial m : ℝ) * (4 ^ m * (d : ℝ) ^ (m + 1)) := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, pow_succ]
            ring
        _ ≤ 2 * (Nat.factorial m : ℝ) * (4 * ((d : ℝ) + 1)) ^ (m + 1) := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            rw [mul_pow]
            have h4 : (4 : ℝ) ^ m ≤ 4 ^ (m + 1) := by rw [pow_succ]; nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 4) m]
            have hdle : (d : ℝ) ^ (m + 1) ≤ ((d : ℝ) + 1) ^ (m + 1) :=
              pow_le_pow_left₀ (Nat.cast_nonneg d) (by linarith) (m + 1)
            exact mul_le_mul h4 hdle (by positivity) (by positivity)
  have hpt_add : ∀ w : EuclideanSpace ℝ (Fin d), (1 + ‖w‖) ^ (2 * m) ≤ 4 ^ m * (1 + ‖w‖ ^ (2 * m)) := fun w => by
    have hmax : 1 + ‖w‖ ≤ 2 * max 1 ‖w‖ := by linarith [le_max_left 1 ‖w‖, le_max_right 1 ‖w‖]
    calc (1 + ‖w‖) ^ (2 * m) ≤ (2 * max 1 ‖w‖) ^ (2 * m) := pow_le_pow_left₀ (by positivity) hmax (2 * m)
      _ = 2 ^ (2 * m) * (max 1 ‖w‖) ^ (2 * m) := mul_pow _ _ _
      _ = 4 ^ m * (max 1 ‖w‖) ^ (2 * m) := by rw [pow_mul]; norm_num
      _ ≤ 4 ^ m * (1 + ‖w‖ ^ (2 * m)) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          rcases le_total 1 ‖w‖ with h | h
          · rw [max_eq_right h]; linarith
          · rw [max_eq_left h, one_pow]; linarith [pow_nonneg (norm_nonneg w) (2 * m)]
  calc ∫ w, (1 + ‖w‖) ^ (2 * m) ∂stdGauss d
      ≤ ∫ w, 4 ^ m * (1 + ‖w‖ ^ (2 * m)) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => by positivity)
          (((integrable_const (1 : ℝ)).add (stdGauss_integrable_norm_pow d (2 * m))).const_mul _)
          (Filter.Eventually.of_forall hpt_add)
    _ = 4 ^ m * (1 + ∫ w, ‖w‖ ^ (2 * m) ∂stdGauss d) := by
        rw [integral_const_mul, integral_add (integrable_const (1 : ℝ)) (stdGauss_integrable_norm_pow d (2 * m)),
          integral_const, probReal_univ, one_smul]
    _ ≤ 4 ^ m * (1 + 2 * (Nat.factorial m : ℝ) * (4 * ((d : ℝ) + 1)) ^ (m + 1)) :=
        mul_le_mul_of_nonneg_left (add_le_add le_rfl hnorm2m) (by positivity)

/-- Nonneg-mean Gaussian gradient directional bound (Section 6.1, splitting at `|⟨u, w⟩| = L`):
if `φ ≥ 0` has `∫ φ ≤ M` and `φ w ≤ B (1 + ‖w‖)`, then for `‖u‖ ≤ 1, L ≥ 1`,
`|⟨gaussGrad φ 0, u⟩| ≤ L * M + 128 * B * (d + 1)^2 * exp(-L^2 / 4)`. -/
theorem abs_gaussGrad_inner_le_of_nonneg_mean {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ_meas : Measurable φ) (hφ_nn : ∀ w, 0 ≤ φ w)
    {M B L : ℝ} (hB : 0 ≤ B) (hL : 1 ≤ L)
    (hmean : ∫ w, φ w ∂stdGauss d ≤ M)
    (hbd : ∀ w, φ w ≤ B * (1 + ‖w‖))
    {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) :
    |inner ℝ (gaussGrad φ 0) u| ≤
      L * M + 128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
  have hφ_poly : HasPolyGrowth φ :=
    ⟨hφ_meas, B, 1, hB, fun w => by rw [abs_of_nonneg (hφ_nn w), pow_one]; exact hbd w⟩
  have hφ_int : Integrable φ (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hφ_poly 0
  have hrew : inner ℝ (gaussGrad φ 0) u = ∫ w, φ w * inner ℝ u w ∂stdGauss d := by
    dsimp [gaussGrad]
    simp only [zero_add]
    rw [real_inner_comm u (∫ w, φ w • w ∂stdGauss d)]
    change innerSL ℝ u (∫ w, φ w • w ∂stdGauss d) = _
    rw [← (innerSL ℝ u).integral_comp_comm]
    · refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp only [innerSL_apply_apply, inner_smul_right]
    · simpa using integrable_hasPolyGrowth_smul_id hφ_poly 0
  rw [hrew]
  let A : Set (EuclideanSpace ℝ (Fin d)) := {w | L ≤ |inner ℝ u w|}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (innerSL ℝ u).continuous.measurable)
  have hpt_split : ∀ w : EuclideanSpace ℝ (Fin d),
      |φ w * inner ℝ u w| ≤ L * φ w + A.indicator (fun w => B * (1 + ‖w‖) ^ 2) w := fun w => by
    rw [abs_mul, abs_of_nonneg (hφ_nn w)]
    by_cases hw : w ∈ A
    · simp only [Set.indicator, hw, ↓reduceIte]
      have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by
        have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
      have h2 : φ w * |inner ℝ u w| ≤ B * (1 + ‖w‖) ^ 2 := by
        calc φ w * |inner ℝ u w| ≤ (B * (1 + ‖w‖)) * (1 + ‖w‖) :=
              mul_le_mul (hbd w) h1 (abs_nonneg _) (by positivity)
          _ = B * (1 + ‖w‖) ^ 2 := by ring
      linarith [mul_nonneg (by linarith : 0 ≤ L) (hφ_nn w)]
    · simp only [Set.indicator, hw, ↓reduceIte, add_zero]
      have hlt : |inner ℝ u w| < L := lt_of_not_ge hw
      nlinarith [hφ_nn w]
  have hint_ind : Integrable (A.indicator (fun w : EuclideanSpace ℝ (Fin d) => B * (1 + ‖w‖) ^ 2)) (stdGauss d) :=
    ((integrable_pow_one_add_norm d 2).const_mul B).indicator hA_meas
  have htail : ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 2) w ∂stdGauss d ≤
      128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
    have hcs := integral_indicator_le_sqrt_mul (μ := stdGauss d)
      (f := fun w : EuclideanSpace ℝ (Fin d) => B * (1 + ‖w‖) ^ 2)
      (measurable_const.mul ((continuous_const.add continuous_norm).pow 2).measurable)
      (fun _ => by positivity)
      (by
        have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (B * (1 + ‖w‖) ^ 2) ^ 2) =
            fun w => B ^ 2 * (1 + ‖w‖) ^ 4 := by funext w; ring
        rw [hsq]; exact (integrable_pow_one_add_norm d 4).const_mul _)
      hA_meas
    have h4 := stdGauss_integral_one_add_norm_pow_even_le d 2
    have h4_le : ∫ w, (B * (1 + ‖w‖) ^ 2) ^ 2 ∂stdGauss d ≤ B ^ 2 * (8192 * ((d : ℝ) + 1) ^ 4) := by
      have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (B * (1 + ‖w‖) ^ 2) ^ 2) =
          fun w => B ^ 2 * (1 + ‖w‖) ^ (2 * 2) := by funext w; ring
      rw [hsq, integral_const_mul]
      refine mul_le_mul_of_nonneg_left (le_trans h4 ?_) (sq_nonneg B)
      have hd1 : (1 : ℝ) ≤ (d : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) d]
      have hpow3 : (1 : ℝ) ≤ ((d : ℝ) + 1) ^ 3 := one_le_pow₀ hd1
      have hpow : ((d : ℝ) + 1) ^ 3 ≤ ((d : ℝ) + 1) ^ 4 := by
        rw [pow_succ]; nlinarith
      norm_num [Nat.factorial]
      rw [mul_pow]; norm_num; nlinarith
    have hprob := stdGauss_prob_inner_ge hu (by linarith : 0 ≤ L)
    calc ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 2) w ∂stdGauss d
        ≤ Real.sqrt ((∫ w, (B * (1 + ‖w‖) ^ 2) ^ 2 ∂stdGauss d) * (stdGauss d A).toReal) := hcs
      _ ≤ Real.sqrt ((B ^ 2 * (8192 * ((d : ℝ) + 1) ^ 4)) * (2 * Real.exp (-L ^ 2 / 2))) :=
          Real.sqrt_le_sqrt (mul_le_mul h4_le hprob ENNReal.toReal_nonneg (by positivity))
      _ = 128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
          have hexp : Real.exp (-L ^ 2 / 2) = Real.exp (-L ^ 2 / 4) ^ 2 := by
            rw [pow_two (Real.exp _), ← Real.exp_add]; congr 1; ring
          have hrew2 : (B ^ 2 * (8192 * ((d : ℝ) + 1) ^ 4)) * (2 * Real.exp (-L ^ 2 / 2)) =
              (128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4)) ^ 2 := by
            rw [hexp]; ring
          rw [hrew2, Real.sqrt_sq (by positivity)]
  calc |∫ w, φ w * inner ℝ u w ∂stdGauss d|
      ≤ ∫ w, |φ w * inner ℝ u w| ∂stdGauss d := abs_integral_le_integral_abs
    _ ≤ ∫ w, (L * φ w + A.indicator (fun w => B * (1 + ‖w‖) ^ 2) w) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
          ((hφ_int.const_mul L).add hint_ind) (Filter.Eventually.of_forall hpt_split)
    _ = L * (∫ w, φ w ∂stdGauss d) + ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 2) w ∂stdGauss d := by
        rw [integral_add (hφ_int.const_mul L) hint_ind, integral_const_mul]
    _ ≤ L * M + 128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) :=
        add_le_add (mul_le_mul_of_nonneg_left hmean (by linarith)) htail

/-- Nonneg-mean Gaussian Hessian directional bound (Section 6.1, splitting at `|⟨u, w⟩| = L`):
if `φ ≥ 0` has `∫ φ ≤ M` and `φ w ≤ B (1 + ‖w‖)`, then for `‖u‖ ≤ 1, L ≥ 1`,
`|gaussHessBilin φ 0 u u| ≤ L^2 * M + 2048 * B * (d + 1)^2 * exp(-L^2 / 4)`. -/
theorem abs_gaussHessBilin_le_of_nonneg_mean {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ_meas : Measurable φ) (hφ_nn : ∀ w, 0 ≤ φ w)
    {M B L : ℝ} (hB : 0 ≤ B) (hL : 1 ≤ L)
    (hmean : ∫ w, φ w ∂stdGauss d ≤ M)
    (hbd : ∀ w, φ w ≤ B * (1 + ‖w‖))
    {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) :
    |gaussHessBilin φ 0 u u| ≤
      L ^ 2 * M + 2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
  have hφ_poly : HasPolyGrowth φ :=
    ⟨hφ_meas, B, 1, hB, fun w => by rw [abs_of_nonneg (hφ_nn w), pow_one]; exact hbd w⟩
  have hφ_int : Integrable φ (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hφ_poly 0
  unfold gaussHessBilin
  simp only [zero_add]
  let A : Set (EuclideanSpace ℝ (Fin d)) := {w | L ≤ |inner ℝ u w|}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (innerSL ℝ u).continuous.measurable)
  have hpt_split : ∀ w : EuclideanSpace ℝ (Fin d),
      |φ w * (inner ℝ u w * inner ℝ u w - inner ℝ u u)| ≤
        L ^ 2 * φ w + A.indicator (fun w => B * (1 + ‖w‖) ^ 3) w := fun w => by
    rw [abs_mul, abs_of_nonneg (hφ_nn w)]
    have huu : 0 ≤ inner ℝ u u ∧ inner ℝ u u ≤ 1 := by
      rw [real_inner_self_eq_norm_sq]; exact ⟨sq_nonneg _, by nlinarith [norm_nonneg u]⟩
    by_cases hw : w ∈ A
    · simp only [Set.indicator, hw, ↓reduceIte]
      have h1 : |inner ℝ u w * inner ℝ u w - inner ℝ u u| ≤ (1 + ‖w‖) ^ 2 := by
        have h2 : |inner ℝ u w| ≤ ‖w‖ := by
          have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
        have hsq : inner ℝ u w * inner ℝ u w ≤ ‖w‖ ^ 2 := by
          rw [← sq, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h2 2
        rw [abs_le]
        constructor <;> nlinarith [norm_nonneg w, mul_self_nonneg (inner ℝ u w)]
      have h2 : φ w * |inner ℝ u w * inner ℝ u w - inner ℝ u u| ≤ B * (1 + ‖w‖) ^ 3 := by
        calc φ w * |inner ℝ u w * inner ℝ u w - inner ℝ u u|
            ≤ (B * (1 + ‖w‖)) * (1 + ‖w‖) ^ 2 := mul_le_mul (hbd w) h1 (abs_nonneg _) (by positivity)
          _ = B * (1 + ‖w‖) ^ 3 := by ring
      linarith [mul_nonneg (sq_nonneg L) (hφ_nn w)]
    · simp only [Set.indicator, hw, ↓reduceIte, add_zero]
      have hlt : |inner ℝ u w| < L := lt_of_not_ge hw
      have hsq_le : inner ℝ u w * inner ℝ u w ≤ L ^ 2 := by
        rw [← sq, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hlt.le 2
      have hbd_in : |inner ℝ u w * inner ℝ u w - inner ℝ u u| ≤ L ^ 2 := by
        rw [abs_le]
        constructor <;> nlinarith [mul_self_nonneg (inner ℝ u w)]
      exact mul_le_mul_of_nonneg_left hbd_in (hφ_nn w) |>.trans_eq (mul_comm _ _)
  have hint_ind : Integrable (A.indicator (fun w : EuclideanSpace ℝ (Fin d) => B * (1 + ‖w‖) ^ 3)) (stdGauss d) :=
    ((integrable_pow_one_add_norm d 3).const_mul B).indicator hA_meas
  have htail : ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 3) w ∂stdGauss d ≤
      2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
    have hcs := integral_indicator_le_sqrt_mul (μ := stdGauss d)
      (f := fun w : EuclideanSpace ℝ (Fin d) => B * (1 + ‖w‖) ^ 3)
      (measurable_const.mul ((continuous_const.add continuous_norm).pow 3).measurable)
      (fun _ => by positivity)
      (by
        have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (B * (1 + ‖w‖) ^ 3) ^ 2) =
            fun w => B ^ 2 * (1 + ‖w‖) ^ 6 := by funext w; ring
        rw [hsq]; exact (integrable_pow_one_add_norm d 6).const_mul _)
      hA_meas
    have h6 := stdGauss_integral_one_add_norm_pow_even_le d 3
    have h6_le : ∫ w, (B * (1 + ‖w‖) ^ 3) ^ 2 ∂stdGauss d ≤ B ^ 2 * (2097152 * ((d : ℝ) + 1) ^ 4) := by
      have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (B * (1 + ‖w‖) ^ 3) ^ 2) =
          fun w => B ^ 2 * (1 + ‖w‖) ^ (2 * 3) := by funext w; ring
      rw [hsq, integral_const_mul]
      refine mul_le_mul_of_nonneg_left (le_trans h6 ?_) (sq_nonneg B)
      have hd1 : (1 : ℝ) ≤ ((d : ℝ) + 1) ^ 4 := one_le_pow₀ (by linarith [Nat.cast_nonneg (α := ℝ) d])
      norm_num [Nat.factorial]
      rw [mul_pow]; norm_num; nlinarith
    have hprob := stdGauss_prob_inner_ge hu (by linarith : 0 ≤ L)
    calc ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 3) w ∂stdGauss d
        ≤ Real.sqrt ((∫ w, (B * (1 + ‖w‖) ^ 3) ^ 2 ∂stdGauss d) * (stdGauss d A).toReal) := hcs
      _ ≤ Real.sqrt ((B ^ 2 * (2097152 * ((d : ℝ) + 1) ^ 4)) * (2 * Real.exp (-L ^ 2 / 2))) :=
          Real.sqrt_le_sqrt (mul_le_mul h6_le hprob ENNReal.toReal_nonneg (by positivity))
      _ = 2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) := by
          have hexp : Real.exp (-L ^ 2 / 2) = Real.exp (-L ^ 2 / 4) ^ 2 := by
            rw [pow_two (Real.exp _), ← Real.exp_add]; congr 1; ring
          have hrew2 : (B ^ 2 * (2097152 * ((d : ℝ) + 1) ^ 4)) * (2 * Real.exp (-L ^ 2 / 2)) =
              (2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4)) ^ 2 := by
            rw [hexp]; ring
          rw [hrew2, Real.sqrt_sq (by positivity)]
  calc |∫ w, φ w * (inner ℝ u w * inner ℝ u w - inner ℝ u u) ∂stdGauss d|
      ≤ ∫ w, |φ w * (inner ℝ u w * inner ℝ u w - inner ℝ u u)| ∂stdGauss d := abs_integral_le_integral_abs
    _ ≤ ∫ w, (L ^ 2 * φ w + A.indicator (fun w => B * (1 + ‖w‖) ^ 3) w) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
          ((hφ_int.const_mul (L ^ 2)).add hint_ind) (Filter.Eventually.of_forall hpt_split)
    _ = L ^ 2 * (∫ w, φ w ∂stdGauss d) + ∫ w, A.indicator (fun w => B * (1 + ‖w‖) ^ 3) w ∂stdGauss d := by
        rw [integral_add (hφ_int.const_mul _) hint_ind, integral_const_mul]
    _ ≤ L ^ 2 * M + 2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) :=
        add_le_add (mul_le_mul_of_nonneg_left hmean (sq_nonneg L)) htail

end GaussianTailMoments

/-! ### Part 3: Smooth Bump IBP, Shifted Hessian Comparison, and Focus Inequality (`eq:focus`) -/
section FocusInequality

variable {d : ℕ}

/-- Elementary `C¹` Hermite cubic step from `0` (on `t ≤ 0`) to `1` (on `t ≥ 1`). -/
noncomputable def smoothStep (t : ℝ) : ℝ :=
  if t ≤ 0 then 0 else if 1 ≤ t then 1 else 3 * t ^ 2 - 2 * t ^ 3

/-- Derivative of `smoothStep`. -/
noncomputable def smoothStepDeriv (t : ℝ) : ℝ :=
  if t ≤ 0 then 0 else if 1 ≤ t then 0 else 6 * t * (1 - t)

lemma smoothStep_bounds (t : ℝ) :
    0 ≤ smoothStep t ∧ smoothStep t ≤ 1 ∧ 0 ≤ smoothStepDeriv t ∧ smoothStepDeriv t ≤ 3 / 2 := by
  unfold smoothStep smoothStepDeriv
  split_ifs with h0 h1
  · norm_num
  · norm_num
  · push Not at h0 h1
    refine ⟨by nlinarith [sq_nonneg t], by nlinarith [sq_nonneg (1 - t)],
      by nlinarith, by nlinarith [sq_nonneg (t - 1 / 2)]⟩

lemma hasDerivAt_smoothStep (t : ℝ) : HasDerivAt smoothStep (smoothStepDeriv t) t := by
  rcases lt_trichotomy t 0 with ht0 | rfl | ht0
  · have hev : smoothStep =ᶠ[nhds t] fun _ => (0 : ℝ) :=
      Filter.eventually_of_mem (Iio_mem_nhds ht0) fun x hx => by simp [smoothStep, le_of_lt hx]
    have hd : smoothStepDeriv t = 0 := by simp [smoothStepDeriv, ht0.le]
    rw [hd]; exact (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq hev
  · rw [show smoothStepDeriv 0 = 0 by simp [smoothStepDeriv]]
    rw [hasDerivAt_iff_tendsto_slope_zero]
    have hbd : ∀ x : ℝ, |x| ≤ 1 / 2 → x ≠ 0 → |x⁻¹ • (smoothStep (0 + x) - smoothStep 0)| ≤ 3 * |x| := by
      intro x hx hx0
      simp only [zero_add, show smoothStep 0 = 0 by simp [smoothStep], sub_zero, smul_eq_mul]
      by_cases hxle : x ≤ 0
      · simp [smoothStep, hxle]
      · push Not at hxle
        have hx1 : ¬(1 ≤ x) := by linarith [(abs_le.mp hx).2]
        simp only [smoothStep, not_le.mpr hxle, hx1, ↓reduceIte]
        have hrew : x⁻¹ * (3 * x ^ 2 - 2 * x ^ 3) = x * (3 - 2 * x) := by field_simp [hx0]
        rw [hrew, abs_mul, abs_of_pos hxle, abs_of_nonneg (by linarith [(abs_le.mp hx).2])]
        nlinarith
    rw [Metric.tendsto_nhds]
    intro ε hε
    refine Filter.eventually_of_mem (inter_mem (nhdsWithin_le_nhds (Metric.ball_mem_nhds (0 : ℝ)
        (lt_min (by norm_num) (by positivity) : (0 : ℝ) < min (1 / 2) (ε / 4))))
      self_mem_nhdsWithin) fun x ⟨hxb, hxne⟩ => ?_
    have hxn : |x| < min (1 / 2) (ε / 4) := by simpa [Metric.mem_ball, Real.dist_eq] using hxb
    have h1 := hbd x (le_trans hxn.le (min_le_left _ _)) hxne
    rw [Real.dist_eq, sub_zero]
    linarith [lt_of_lt_of_le hxn (min_le_right _ _)]
  · rcases lt_trichotomy t 1 with ht1 | rfl | ht1
    · have hev : smoothStep =ᶠ[nhds t] fun x => 3 * x ^ 2 - 2 * x ^ 3 :=
        Filter.eventually_of_mem (Ioo_mem_nhds ht0 ht1) fun x ⟨hx0, hx1⟩ => by
          simp [smoothStep, not_le.mpr hx0, not_le.mpr hx1]
      have hd : smoothStepDeriv t = 6 * t * (1 - t) := by
        simp [smoothStepDeriv, not_le.mpr ht0, not_le.mpr ht1]
      rw [hd]
      have hpoly : HasDerivAt (fun x : ℝ => 3 * x ^ 2 - 2 * x ^ 3) (6 * t * (1 - t)) t := by
        have h1 := ((hasDerivAt_pow 2 t).const_mul 3).sub ((hasDerivAt_pow 3 t).const_mul 2)
        convert h1 using 1; ring
      exact hpoly.congr_of_eventuallyEq hev
    · rw [show smoothStepDeriv 1 = 0 by simp [smoothStepDeriv]]
      rw [hasDerivAt_iff_tendsto_slope_zero]
      have hbd : ∀ x : ℝ, |x| ≤ 1 / 2 → x ≠ 0 → |x⁻¹ • (smoothStep (1 + x) - smoothStep 1)| ≤ 3 * |x| := by
        intro x hx hx0
        simp only [show smoothStep 1 = 1 by simp [smoothStep], smul_eq_mul]
        by_cases hxge : 0 ≤ x
        · have h1x : 1 ≤ 1 + x := by linarith
          have h0x : ¬(1 + x ≤ 0) := by linarith
          simp [smoothStep, h1x, h0x]
        · push Not at hxge
          have h1x : ¬(1 ≤ 1 + x) := by linarith
          have h0x : ¬(1 + x ≤ 0) := by linarith [(abs_le.mp hx).1]
          simp only [smoothStep, h0x, h1x, ↓reduceIte]
          have hrew : x⁻¹ * (3 * (1 + x) ^ 2 - 2 * (1 + x) ^ 3 - 1) = (-x) * (3 + 2 * x) := by
            field_simp [hx0]; ring
          rw [hrew, abs_mul, abs_neg, abs_of_neg hxge, abs_of_nonneg (by linarith [(abs_le.mp hx).1])]
          nlinarith [(abs_le.mp hx).1]
      rw [Metric.tendsto_nhds]
      intro ε hε
      refine Filter.eventually_of_mem (inter_mem (nhdsWithin_le_nhds (Metric.ball_mem_nhds (0 : ℝ)
          (lt_min (by norm_num) (by positivity) : (0 : ℝ) < min (1 / 2) (ε / 4))))
        self_mem_nhdsWithin) fun x ⟨hxb, hxne⟩ => ?_
      have hxn : |x| < min (1 / 2) (ε / 4) := by simpa [Metric.mem_ball, Real.dist_eq] using hxb
      have h1 := hbd x (le_trans hxn.le (min_le_left _ _)) hxne
      have hlt : |x| < ε / 4 := lt_of_lt_of_le hxn (min_le_right _ _)
      rw [Real.dist_eq, sub_zero]
      linarith
    · have hev : smoothStep =ᶠ[nhds t] fun _ => (1 : ℝ) :=
        Filter.eventually_of_mem (Ioi_mem_nhds ht1) fun x hx => by
          have h1x : 1 < x := Set.mem_Ioi.mp hx
          have h0 : ¬(x ≤ 0) := by linarith
          simp [smoothStep, h0, le_of_lt h1x]
      have hd : smoothStepDeriv t = 0 := by simp [smoothStepDeriv, not_le.mpr ht0, ht1.le]
      rw [hd]; exact (hasDerivAt_const t (1 : ℝ)).congr_of_eventuallyEq hev

lemma continuous_smoothStepDeriv : Continuous smoothStepDeriv := by
  have heq : smoothStepDeriv = fun t => 6 * max 0 (min t 1) * (1 - max 0 (min t 1)) := by
    funext t; unfold smoothStepDeriv
    split_ifs with h0 h1
    · rw [min_eq_left (by linarith), max_eq_left h0]; ring
    · rw [min_eq_right h1, max_eq_right (by norm_num)]; ring
    · push Not at h0 h1; rw [min_eq_left h1.le, max_eq_right h0.le]
  rw [heq]; fun_prop

/-- Two-sided `C¹` tail bump `ψ_L(t)`: `0` for `|t| ≤ L`, `1` for `|t| ≥ 2 L`, `|ψ_L'| ≤ 3 / L`. -/
noncomputable def smoothBump (L t : ℝ) : ℝ :=
  smoothStep ((t - L) / L) + smoothStep ((-t - L) / L)

noncomputable def smoothBumpDeriv (L t : ℝ) : ℝ :=
  (smoothStepDeriv ((t - L) / L) - smoothStepDeriv ((-t - L) / L)) / L

lemma smoothBump_properties {L : ℝ} (hL : 0 < L) (t : ℝ) :
    HasDerivAt (smoothBump L) (smoothBumpDeriv L t) t ∧
    0 ≤ smoothBump L t ∧ smoothBump L t ≤ 1 ∧
    (|t| ≤ L → smoothBump L t = 0 ∧ smoothBumpDeriv L t = 0) ∧
    (2 * L ≤ |t| → smoothBump L t = 1) ∧
    |smoothBumpDeriv L t| ≤ 3 / L := by
  have h1 : HasDerivAt (fun x => (x - L) / L) (1 / L) t := by
    simpa using ((hasDerivAt_id t).sub_const L).div_const L
  have h2 : HasDerivAt (fun x => (-x - L) / L) (-1 / L) t := by
    simpa using (((hasDerivAt_id t).neg).sub_const L).div_const L
  have hder : HasDerivAt (smoothBump L) (smoothBumpDeriv L t) t := by
    have ha := (hasDerivAt_smoothStep ((t - L) / L)).comp t h1
    have hb := (hasDerivAt_smoothStep ((-t - L) / L)).comp t h2
    have hfun : smoothBump L = fun x => smoothStep ((x - L) / L) + smoothStep ((-x - L) / L) := rfl
    rw [hfun]
    exact (ha.add hb).congr_deriv (by unfold smoothBumpDeriv; ring)
  have hb1 := smoothStep_bounds ((t - L) / L)
  have hb2 := smoothStep_bounds ((-t - L) / L)
  refine ⟨hder, by unfold smoothBump; linarith, ?_, ?_, ?_, ?_⟩
  · unfold smoothBump
    by_cases ht : 0 ≤ t
    · have hneg : (-t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hL.le
      rw [show smoothStep ((-t - L) / L) = 0 by simp [smoothStep, hneg]]
      linarith
    · have hpos : (t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hL.le
      rw [show smoothStep ((t - L) / L) = 0 by simp [smoothStep, hpos]]
      linarith
  · intro hle
    have h1le : (t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith [(abs_le.mp hle).2]) hL.le
    have h2le : (-t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith [(abs_le.mp hle).1]) hL.le
    simp [smoothBump, smoothBumpDeriv, smoothStep, smoothStepDeriv, h1le, h2le]
  · intro hge
    unfold smoothBump
    rcases le_abs.mp hge with h | h
    · have h1ge : 1 ≤ (t - L) / L := (one_le_div hL).mpr (by linarith)
      have h1n : ¬((t - L) / L ≤ 0) := by linarith
      have h2le : (-t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hL.le
      simp [smoothStep, h1ge, h1n, h2le]
    · have h2ge : 1 ≤ (-t - L) / L := (one_le_div hL).mpr (by linarith)
      have h2n : ¬((-t - L) / L ≤ 0) := by linarith
      have h1le : (t - L) / L ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hL.le
      simp [smoothStep, h2ge, h2n, h1le]
  · unfold smoothBumpDeriv
    rw [abs_div, abs_of_pos hL]
    refine div_le_div_of_nonneg_right ?_ hL.le
    rw [abs_le]; constructor <;> linarith

/-- Helper: Fréchet gradient of `y ↦ ⟨gaussMollifyGrad l ε y, u⟩` and its inner product formula
against any direction `v`. -/
private lemma gaussMollify_grad_inner_fderiv {l : EuclideanSpace ℝ (Fin d) → ℝ}
    (hl_poly : HasPolyGrowth l) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (u : EuclideanSpace ℝ (Fin d)) :
    let Gvec : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun x =>
      (ε⁻¹) ^ 2 • ((∫ w, (l (ε • (ε⁻¹ • x + w)) * inner ℝ u w) • w ∂stdGauss d) -
        gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • x) • u)
    (∀ x, HasFDerivAt (fun y => inner ℝ (gaussMollifyGrad l ε y) u) (innerSL ℝ (Gvec x)) x) ∧
    (∀ x v, inner ℝ (Gvec x) v = (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u v) := by
  intro Gvec
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hfderiv : ∀ x, HasFDerivAt (fun y => inner ℝ (gaussMollifyGrad l ε y) u) (innerSL ℝ (Gvec x)) x := fun x => by
    have h1 := hasFDerivAt_gaussGrad_inner hsp (ε⁻¹ • x) u
    have hlin : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => ε⁻¹ • y)
        (ε⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x :=
      (hasFDerivAt_id x).const_smul ε⁻¹
    have hcomp := (h1.comp x hlin).const_mul ε⁻¹
    have hrew : (fun y : EuclideanSpace ℝ (Fin d) => inner ℝ (gaussMollifyGrad l ε y) u) =
        fun y => ε⁻¹ * inner ℝ (gaussGrad (fun w => l (ε • w)) (ε⁻¹ • y)) u := by
      funext y; rw [gaussMollifyGrad_eq_gaussGrad l hε0.ne' y, inner_smul_left, RCLike.conj_to_real]
    rw [hrew]
    refine hcomp.congr_fderiv ?_
    ext v
    simp only [Gvec, ContinuousLinearMap.comp_apply, ContinuousLinearMap.id_apply,
      _root_.smul_apply, sub_apply, innerSL_apply_apply, inner_smul_left, inner_sub_left,
      inner_smul_right, RCLike.conj_to_real, smul_eq_mul]
    ring
  have hinner : ∀ x v, inner ℝ (Gvec x) v = (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u v := by
    intro x v
    dsimp [Gvec, gaussHessBilin, gaussSmooth]
    rw [inner_smul_left, RCLike.conj_to_real, inner_sub_left, inner_smul_left, RCLike.conj_to_real]
    congr 1
    have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (l (ε • (ε⁻¹ • x + w)) * inner ℝ u w) • w) (stdGauss d) := by
      obtain ⟨hm, C, k, hC, hbd⟩ := hsp
      refine Integrable.mono' ((integrable_pow_one_add_norm d (k + 2)).const_mul
          (C * (1 + ‖ε⁻¹ • x‖) ^ k * ‖u‖))
        (((hm.comp (continuous_const.add continuous_id).measurable).mul
          (innerSL ℝ u).continuous.measurable).smul measurable_id).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [norm_smul, Real.norm_eq_abs, abs_mul]
      have htri : 1 + ‖ε⁻¹ • x + w‖ ≤ (1 + ‖ε⁻¹ • x‖) * (1 + ‖w‖) := by
        have := norm_add_le (ε⁻¹ • x) w; nlinarith [norm_nonneg (ε⁻¹ • x), norm_nonneg w]
      have h1 : |l (ε • (ε⁻¹ • x + w))| ≤ C * (1 + ‖ε⁻¹ • x‖) ^ k * (1 + ‖w‖) ^ k := by
        calc |l (ε • (ε⁻¹ • x + w))| ≤ C * (1 + ‖ε⁻¹ • x + w‖) ^ k := hbd _
          _ ≤ C * ((1 + ‖ε⁻¹ • x‖) * (1 + ‖w‖)) ^ k :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
          _ = C * (1 + ‖ε⁻¹ • x‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
      have h2 : |inner ℝ u w| * ‖w‖ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by
        have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg u, norm_nonneg w]
      rw [pow_add]
      linarith [mul_le_mul h1 h2 (by positivity) (by positivity)]
    rw [real_inner_comm v,
      show inner ℝ v _ = innerSL ℝ v _ from rfl,
      ← (innerSL ℝ v).integral_comp_comm hint_w,
      ← integral_mul_const, ← integral_sub ((innerSL ℝ v).integrable_comp hint_w)
        ((integrable_hasPolyGrowth_shift hsp (ε⁻¹ • x)).mul_const _)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    simp only [innerSL_apply_apply, inner_smul_right]
    ring
  exact ⟨hfderiv, hinner⟩

/-- Key Gaussian-mollified Hessian identity: for `l_ε = gaussMollify l ε` (`0 < ε ≤ 1`, `K`-Lipschitz),
`gaussHessBilin l_ε z u u = ∫ w, H_ε (z + w) ∂stdGauss d` where `H_ε w = ε⁻² gaussHessBilin (l(ε·)) (ε⁻¹ w) u u ≥ 0`. -/
private lemma gaussMollify_hess_eq_integral {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (z u : EuclideanSpace ℝ (Fin d)) :
    let lε := gaussMollify l ε
    let gε := gaussMollifyGrad l ε
    let Hε : EuclideanSpace ℝ (Fin d) → ℝ := fun x =>
      (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u u
    (∀ x, HasDerivAt (fun s : ℝ => inner ℝ (gε (x + s • u)) u) (Hε x) 0) ∧
    (∀ x, |Hε x| ≤ K * ‖u‖ ^ 2 / ε) ∧
    Continuous Hε ∧
    gaussHessBilin lε z u u = ∫ w, Hε (z + w) ∂stdGauss d := by
  intro lε gε Hε
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hlip_s : ∀ a b, |l (ε • a) - l (ε • b)| ≤ (K * ε) * ‖a - b‖ := fun a b => by
    calc |l (ε • a) - l (ε • b)| ≤ K * ‖ε • a - ε • b‖ := hlip _ _
      _ = K * (ε * ‖a - b‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hε0]
      _ = (K * ε) * ‖a - b‖ := by ring
  let Gvec : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun x =>
    (ε⁻¹) ^ 2 • ((∫ w, (l (ε • (ε⁻¹ • x + w)) * inner ℝ u w) • w ∂stdGauss d) -
      gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • x) • u)
  obtain ⟨hG_fderiv, hG_inner⟩ := gaussMollify_grad_inner_fderiv hl_poly hε0 hε1 u
  have hH_bd : ∀ x, |Hε x| ≤ K * ‖u‖ ^ 2 / ε := fun x => by
    dsimp [Hε]
    rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
    have h1 := abs_gaussHessBilin_le_of_lipschitz (mul_nonneg hK hε0.le) hlip_s (ε⁻¹ • x) u u
    calc (ε⁻¹) ^ 2 * |gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u u|
        ≤ (ε⁻¹) ^ 2 * ((K * ε) * ‖u‖ * ‖u‖) := mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
      _ = K * ‖u‖ ^ 2 / ε := by field_simp [hε0.ne']
  have hH_deriv : ∀ x, HasDerivAt (fun s : ℝ => inner ℝ (gε (x + s • u)) u) (Hε x) (0 : ℝ) := fun x => by
    have hline := hasDerivAt_gaussGrad_line hsp (ε⁻¹ • x) u 0
    have hlin : HasDerivAt (fun s : ℝ => ε⁻¹ * s) ε⁻¹ (0 : ℝ) := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul ε⁻¹
    have hc := (by simpa using hline : HasDerivAt (fun s => inner ℝ (gaussGrad (fun y => l (ε • y))
        (ε⁻¹ • x + s • u)) u) _ (ε⁻¹ * (0 : ℝ))).comp (0 : ℝ) hlin
    have hfun : (fun s => inner ℝ (gaussGrad (fun y => l (ε • y)) (ε⁻¹ • x + s • u)) u) ∘
        (fun s : ℝ => ε⁻¹ * s) = fun s : ℝ => ε * inner ℝ (gε (x + s • u)) u := by
      funext s
      simp only [Function.comp_def, gε, gaussMollifyGrad_eq_gaussGrad l hε0.ne', inner_smul_left,
        RCLike.conj_to_real, ← mul_assoc, mul_inv_cancel₀ hε0.ne', one_mul]
      congr 2; rw [smul_add, smul_smul]
    rw [hfun] at hc
    have hdiv := hc.const_mul ε⁻¹
    have hfun2 : (fun s : ℝ => ε⁻¹ * (ε * inner ℝ (gε (x + s • u)) u)) =
        fun s : ℝ => inner ℝ (gε (x + s • u)) u := by
      funext s; rw [← mul_assoc, inv_mul_cancel₀ hε0.ne', one_mul]
    rw [hfun2] at hdiv
    refine hdiv.congr_deriv ?_
    dsimp [Hε]; ring
  have hbilin_cont : ∀ v : EuclideanSpace ℝ (Fin d),
      Continuous (fun x => (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u v) := fun v => by
    refine continuous_const.mul (continuous_iff_continuousAt.mpr fun x => ?_)
    rw [Metric.continuousAt_iff]
    intro δ hδ
    let Mv : ℝ := ∫ w, |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂stdGauss d
    have hint_mv : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        |inner ℝ u w * inner ℝ v w - inner ℝ u v|) (stdGauss d) := by
      refine Integrable.mono' ((integrable_pow_one_add_norm d 2).const_mul (2 * ‖u‖ * ‖v‖))
        (continuous_abs.measurable.comp
          (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_abs]
      calc |inner ℝ u w * inner ℝ v w - inner ℝ u v|
          ≤ |inner ℝ u w * inner ℝ v w| + |inner ℝ u v| := abs_sub _ _
        _ ≤ (‖u‖ * ‖w‖) * (‖v‖ * ‖w‖) + ‖u‖ * ‖v‖ := by
            rw [abs_mul]; exact add_le_add (mul_le_mul (abs_real_inner_le_norm u w)
              (abs_real_inner_le_norm v w) (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm u v)
        _ ≤ (2 * ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 2 := by
            have : 0 ≤ ‖u‖ * ‖v‖ := by positivity
            nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
    have hMv_nn : 0 ≤ Mv := integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by
      dsimp only [Pi.zero_apply]; exact abs_nonneg _)
    refine ⟨δ / (K * Mv + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]
    dsimp [gaussHessBilin]
    rw [← integral_sub (integrable_gaussHessBilin_integrand hsp (ε⁻¹ • y) u v)
      (integrable_gaussHessBilin_integrand hsp (ε⁻¹ • x) u v)]
    have hdiff : |∫ w, (l (ε • (ε⁻¹ • y + w)) * (inner ℝ u w * inner ℝ v w - inner ℝ u v) -
        l (ε • (ε⁻¹ • x + w)) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)) ∂stdGauss d| ≤ K * ‖y - x‖ * Mv := by
      calc _ ≤ ∫ w, |l (ε • (ε⁻¹ • y + w)) * (inner ℝ u w * inner ℝ v w - inner ℝ u v) -
            l (ε • (ε⁻¹ • x + w)) * (inner ℝ u w * inner ℝ v w - inner ℝ u v)| ∂stdGauss d :=
            abs_integral_le_integral_abs
        _ ≤ ∫ w, (K * ‖y - x‖) * |inner ℝ u w * inner ℝ v w - inner ℝ u v| ∂stdGauss d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
              (hint_mv.const_mul _) (Filter.Eventually.of_forall fun w => by
                dsimp only
                rw [← sub_mul, abs_mul]
                refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
                have hrew : ε • (ε⁻¹ • y + w) - ε • (ε⁻¹ • x + w) = y - x := by
                  rw [smul_add, smul_add, smul_smul, smul_smul, mul_inv_cancel₀ hε0.ne', one_smul, one_smul]; abel
                have h1 := hlip (ε • (ε⁻¹ • y + w)) (ε • (ε⁻¹ • x + w))
                rwa [hrew] at h1)
        _ = K * ‖y - x‖ * Mv := integral_const_mul _ _
    have hyn : ‖y - x‖ < δ / (K * Mv + 1) := by simpa [dist_eq_norm] using hy
    have : K * ‖y - x‖ * Mv < (K * Mv + 1) * (δ / (K * Mv + 1)) := by
      nlinarith [norm_nonneg (y - x), show 0 ≤ K * Mv by positivity]
    linarith [mul_div_cancel₀ δ (by positivity : K * Mv + 1 ≠ 0)]
  have hH_cont : Continuous Hε := hbilin_cont u
  have hlε_lip := gaussMollify_lipschitz hK hlip hε0 hε1
  have hlε_poly := hasPolyGrowth_of_lipschitz hK hlε_lip
  have hgε_cont := continuous_gaussMollifyGrad hl_poly hε0 hε1
  have hgε_poly : HasPolyGrowth (fun x => ‖gε x‖) :=
    ⟨hgε_cont.norm.measurable, K, 0, hK, fun x => by
      rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]; exact norm_gaussMollifyGrad_le hK hlip hε0 x⟩
  have h1 := gaussHessBilin_eq_integral_fderiv hlε_poly hgε_cont hgε_poly
    (hasFDerivAt_gaussMollify hl_poly hε0 hε1) z u u
  have h2 : ∫ w, inner ℝ (gε (z + w)) u * inner ℝ u w ∂stdGauss d =
      inner ℝ (gaussGrad (fun x => inner ℝ (gε x) u) z) u := by
    dsimp [gaussGrad]
    rw [real_inner_comm u (∫ w, inner ℝ (gε (z + w)) u • w ∂stdGauss d)]
    change _ = innerSL ℝ u (∫ w, inner ℝ (gε (z + w)) u • w ∂stdGauss d)
    rw [← (innerSL ℝ u).integral_comp_comm]
    · refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp only [innerSL_apply_apply, inner_smul_right]
    · have hpg : HasPolyGrowth (fun x => inner ℝ (gε x) u) :=
        ⟨(hgε_cont.inner continuous_const).measurable, K * ‖u‖, 0, by positivity, fun x => by
          rw [pow_zero, mul_one]
          exact le_trans (abs_real_inner_le_norm _ _)
            (mul_le_mul_of_nonneg_right (norm_gaussMollifyGrad_le hK hlip hε0 x) (norm_nonneg u))⟩
      exact integrable_hasPolyGrowth_smul_id hpg z
  have hG_cont : Continuous Gvec := by
    have hcoord_c : ∀ i : Fin d, Continuous (fun x => Gvec x i) := fun i => by
      have h : (fun x => Gvec x i) = fun x =>
          (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u (EuclideanSpace.single i 1) := by
        funext x
        rw [show Gvec x i = inner ℝ (Gvec x) (EuclideanSpace.single i 1) by simp [EuclideanSpace.inner_single_right]]
        exact hG_inner x (EuclideanSpace.single i 1)
      rw [h]; exact hbilin_cont (EuclideanSpace.single i 1)
    exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp (continuous_pi hcoord_c)
  have hG_poly : HasPolyGrowth (fun x => ‖Gvec x‖) := by
    refine ⟨hG_cont.norm.measurable, K * ‖u‖ * Real.sqrt d / ε, 0, by positivity, fun x => ?_⟩
    rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]
    have hbd_i : ∀ i : Fin d, |Gvec x i| ≤ K * ‖u‖ / ε := fun i => by
      have hrew : Gvec x i = (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u (EuclideanSpace.single i 1) := by
        rw [show Gvec x i = inner ℝ (Gvec x) (EuclideanSpace.single i 1) by simp [EuclideanSpace.inner_single_right]]
        exact hG_inner x (EuclideanSpace.single i 1)
      rw [hrew, abs_mul, abs_of_nonneg (sq_nonneg _)]
      have hle := abs_gaussHessBilin_le_of_lipschitz (mul_nonneg hK hε0.le) hlip_s (ε⁻¹ • x) u (EuclideanSpace.single i 1)
      have hei : ‖(EuclideanSpace.single i (1 : ℝ) : EuclideanSpace ℝ (Fin d))‖ = 1 := by simp
      rw [hei, mul_one] at hle
      calc (ε⁻¹) ^ 2 * |gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u (EuclideanSpace.single i 1)|
          ≤ (ε⁻¹) ^ 2 * ((K * ε) * ‖u‖) := mul_le_mul_of_nonneg_left hle (sq_nonneg _)
        _ = K * ‖u‖ / ε := by field_simp [hε0.ne']
    have hsq : ‖Gvec x‖ ^ 2 ≤ (K * ‖u‖ * Real.sqrt d / ε) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      calc ∑ i : Fin d, ‖Gvec x i‖ ^ 2
          ≤ ∑ _i : Fin d, (K * ‖u‖ / ε) ^ 2 := Finset.sum_le_sum fun i _ => by
            rw [Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hbd_i i) 2
        _ = (d : ℝ) * (K * ‖u‖ / ε) ^ 2 := by simp
        _ = (K * ‖u‖ * Real.sqrt d / ε) ^ 2 := by
            field_simp [hε0.ne']
            rw [Real.sq_sqrt (Nat.cast_nonneg d)]
            ring
    nlinarith [norm_nonneg (Gvec x), show 0 ≤ K * ‖u‖ * Real.sqrt d / ε by positivity]
  have hpg_gu : HasPolyGrowth (fun x => inner ℝ (gε x) u) :=
    ⟨(hgε_cont.inner continuous_const).measurable, K * ‖u‖, 0, by positivity, fun x => by
      rw [pow_zero, mul_one]
      exact le_trans (abs_real_inner_le_norm _ _)
        (mul_le_mul_of_nonneg_right (norm_gaussMollifyGrad_le hK hlip hε0 x) (norm_nonneg u))⟩
  have hibp2 := gaussGrad_inner_eq_integral_fderiv hpg_gu hG_cont hG_poly hG_fderiv z u
  refine ⟨hH_deriv, hH_bd, hH_cont, ?_⟩
  rw [h1, h2, hibp2]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => hG_inner (z + w) u)

/-- Abstract directional Gaussian integration by parts for bounded `C¹` functions:
if `φ, Dφ` are continuous and bounded and `∂_u φ(x) = Dφ(x)` everywhere, then
`∫ w, Dφ w ∂stdGauss d = ∫ w, φ w * ⟨u, w⟩ ∂stdGauss d`. -/
lemma gauss_directional_ibp {φ Dφ : EuclideanSpace ℝ (Fin d) → ℝ} {u : EuclideanSpace ℝ (Fin d)}
    {C1 C2 : ℝ} (hC1 : 0 ≤ C1)
    (hφ_cont : Continuous φ) (hDφ_cont : Continuous Dφ)
    (hφ_bd : ∀ x, |φ x| ≤ C1) (hDφ_bd : ∀ x, |Dφ x| ≤ C2)
    (hder : ∀ x, HasDerivAt (fun t : ℝ => φ (x + t • u)) (Dφ x) (0 : ℝ)) :
    ∫ w, Dφ w ∂stdGauss d = ∫ w, φ w * inner ℝ u w ∂stdGauss d := by
  have hφ_poly : HasPolyGrowth φ :=
    ⟨hφ_cont.measurable, C1, 0, hC1, fun x => by rw [pow_zero, mul_one]; exact hφ_bd x⟩
  have hd_left : HasDerivAt (fun s : ℝ => gaussSmooth φ (s • u))
      (∫ w, φ w * inner ℝ u w ∂stdGauss d) 0 := by
    have h1 := hasDerivAt_gaussSmooth_line hφ_poly 0 u 0
    simp only [zero_add, zero_smul] at h1
    have heq : inner ℝ (gaussGrad φ 0) u = ∫ w, φ w * inner ℝ u w ∂stdGauss d := by
      dsimp [gaussGrad]; simp only [zero_add]
      rw [real_inner_comm u (∫ w, φ w • w ∂stdGauss d)]
      change innerSL ℝ u (∫ w, φ w • w ∂stdGauss d) = _
      rw [← (innerSL ℝ u).integral_comp_comm (by simpa using integrable_hasPolyGrowth_smul_id hφ_poly 0)]
      exact integral_congr_ae (Filter.Eventually.of_forall fun w => by simp [innerSL_apply_apply])
    rwa [heq] at h1
  have hd_right : HasDerivAt (fun s : ℝ => gaussSmooth φ (s • u))
      (∫ w, Dφ w ∂stdGauss d) 0 := by
    have hres := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := stdGauss d)
      (F := fun s w => φ (s • u + w)) (F' := fun s w => Dφ (s • u + w))
      (s := Metric.closedBall (0 : ℝ) 1) (Metric.closedBall_mem_nhds 0 zero_lt_one)
      (Filter.Eventually.of_forall fun s =>
        (hφ_cont.comp (by fun_prop : Continuous fun w : EuclideanSpace ℝ (Fin d) => s • u + w)).aestronglyMeasurable)
      (by simpa using integrable_hasPolyGrowth_shift hφ_poly 0)
      (hDφ_cont.comp (by fun_prop : Continuous fun w : EuclideanSpace ℝ (Fin d) => (0 : ℝ) • u + w)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w s _ => by rw [Real.norm_eq_abs]; exact hDφ_bd _)
      (integrable_const C2)
      (Filter.Eventually.of_forall fun w s _ => by
        have hshift : HasDerivAt (fun t : ℝ => t - s) 1 s := by
          simpa using (hasDerivAt_id s).sub_const s
        have h0 : HasDerivAt (fun t : ℝ => φ (s • u + w + t • u)) (Dφ (s • u + w)) (s - s) := by
          simpa using hder (s • u + w)
        have hcomp := HasDerivAt.comp (h := fun t : ℝ => t - s) s h0 hshift
        have hfun : (fun t : ℝ => φ (s • u + w + t • u)) ∘ (fun t : ℝ => t - s) =
            fun t : ℝ => φ (t • u + w) := by
          funext t; dsimp only [Function.comp_def]; congr 1; rw [sub_smul]; abel
        rw [hfun, mul_one] at hcomp
        exact hcomp)
    simpa [gaussSmooth] using hres.2
  exact hd_right.unique hd_left

/-- Unshifted smooth-bump directional IBP tail bound for `gaussMollify`:
for convex `K`-Lipschitz `l`, unit `e, u`, `L ≥ 2`, `0 < ε ≤ 1`,
`∫ w, smoothBump L (⟨e, w⟩) * H_ε(w) ∂stdGauss d ≤ 8 * K * exp(-L^2 / 4)`. -/
private lemma gaussMollify_hess_bump_tail_le {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    {ε L : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (hL : 2 ≤ L)
    {e u : EuclideanSpace ℝ (Fin d)} (he : ‖e‖ ≤ 1) (hu : ‖u‖ ≤ 1) :
    let Hε : EuclideanSpace ℝ (Fin d) → ℝ := fun x =>
      (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u u
    ∫ w, smoothBump L (inner ℝ e w) * Hε w ∂stdGauss d ≤
      8 * K * Real.exp (-L ^ 2 / 4) := by
  intro Hε
  have hL_pos : 0 < L := by linarith
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hgε_cont := continuous_gaussMollifyGrad hl_poly hε0 hε1
  let gε := gaussMollifyGrad l ε
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun w => smoothBump L (inner ℝ e w) * inner ℝ (gε w) u
  have hgu_bd : ∀ w, |inner ℝ (gε w) u| ≤ K := fun w =>
    calc |inner ℝ (gε w) u| ≤ ‖gε w‖ * ‖u‖ := abs_real_inner_le_norm _ _
      _ ≤ K * 1 := mul_le_mul (norm_gaussMollifyGrad_le hK hlip hε0 w) hu (norm_nonneg u) hK
      _ = K := mul_one K
  have hhm := gaussMollify_hess_eq_integral hK hlip hε0 hε1 0 u
  have hψ_cont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => smoothBump L (inner ℝ e w)) :=
    (continuous_iff_continuousAt.mpr fun t => (smoothBump_properties hL_pos t).1.continuousAt).comp
      (innerSL ℝ e).continuous
  have hψ'_cont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => smoothBumpDeriv L (inner ℝ e w)) := by
    have h1 : Continuous (smoothBumpDeriv L) := by
      unfold smoothBumpDeriv
      exact ((continuous_smoothStepDeriv.comp (by fun_prop)).sub
        (continuous_smoothStepDeriv.comp (by fun_prop))).div_const L
    exact h1.comp (innerSL ℝ e).continuous
  have hφ_cont : Continuous φ := hψ_cont.mul (hgε_cont.inner continuous_const)
  have hφ_bd : ∀ w, |φ w| ≤ K := fun w => by
    dsimp [φ]
    rw [abs_mul, abs_of_nonneg (smoothBump_properties hL_pos _).2.1]
    calc smoothBump L (inner ℝ e w) * |inner ℝ (gε w) u| ≤ 1 * K :=
          mul_le_mul (smoothBump_properties hL_pos _).2.2.1 (hgu_bd w) (abs_nonneg _) zero_le_one
      _ = K := one_mul K
  let Dφ : EuclideanSpace ℝ (Fin d) → ℝ := fun w =>
    smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u +
      smoothBump L (inner ℝ e w) * Hε w
  have hDφ_bd : ∀ w, |Dφ w| ≤ (3 / L) * K + K / ε := fun w => by
    dsimp [Dφ]
    have h1 : |smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u| ≤ (3 / L) * K := by
      rw [abs_mul, abs_mul]
      have heu : |inner ℝ e u| ≤ 1 := by
        calc |inner ℝ e u| ≤ ‖e‖ * ‖u‖ := abs_real_inner_le_norm e u
          _ ≤ 1 * 1 := mul_le_mul he hu (norm_nonneg u) zero_le_one
          _ = 1 := one_mul 1
      calc |smoothBumpDeriv L (inner ℝ e w)| * |inner ℝ e u| * |inner ℝ (gε w) u|
          ≤ (3 / L) * 1 * K := mul_le_mul (mul_le_mul (smoothBump_properties hL_pos _).2.2.2.2.2 heu
              (abs_nonneg _) (by positivity)) (hgu_bd w) (abs_nonneg _) (by positivity)
        _ = (3 / L) * K := by ring
    have h2 : |smoothBump L (inner ℝ e w) * Hε w| ≤ K / ε := by
      rw [abs_mul, abs_of_nonneg (smoothBump_properties hL_pos _).2.1]
      have hH : |Hε w| ≤ K / ε := by
        calc |Hε w| ≤ K * ‖u‖ ^ 2 / ε := hhm.2.1 w
          _ ≤ K * 1 ^ 2 / ε := by
              refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ hK) hε0.le
              exact pow_le_pow_left₀ (norm_nonneg u) hu 2
          _ = K / ε := by ring
      calc smoothBump L (inner ℝ e w) * |Hε w| ≤ 1 * (K / ε) :=
            mul_le_mul (smoothBump_properties hL_pos _).2.2.1 hH (abs_nonneg _) zero_le_one
        _ = K / ε := one_mul _
    exact le_trans (abs_add_le _ _) (add_le_add h1 h2)
  have hDφ_cont : Continuous Dφ :=
    ((hψ'_cont.mul continuous_const).mul (hgε_cont.inner continuous_const)).add (hψ_cont.mul hhm.2.2.1)
  have hder_φ : ∀ x, HasDerivAt (fun t : ℝ => φ (x + t • u)) (Dφ x) (0 : ℝ) := fun x => by
    have hline : HasDerivAt (fun t : ℝ => inner ℝ e (x + t • u)) (inner ℝ e u) (0 : ℝ) := by
      have hrew : (fun t : ℝ => inner ℝ e (x + t • u)) = fun t => inner ℝ e x + t * inner ℝ e u := by
        funext t; rw [inner_add_right, inner_smul_right]
      rw [hrew]
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (inner ℝ e u)).const_add (inner ℝ e x)
    have hψ_1d : HasDerivAt (fun t : ℝ => smoothBump L (inner ℝ e (x + t • u)))
        (smoothBumpDeriv L (inner ℝ e x) * inner ℝ e u) (0 : ℝ) := by
      have hcomp := (by simpa using (smoothBump_properties hL_pos (inner ℝ e x)).1 :
        HasDerivAt (smoothBump L) _ (inner ℝ e (x + (0 : ℝ) • u))).comp (0 : ℝ) hline
      exact hcomp
    have hmul := hψ_1d.mul (hhm.1 x)
    have hfun : (fun t : ℝ => smoothBump L (inner ℝ e (x + t • u)) * inner ℝ (gε (x + t • u)) u) =
        fun t : ℝ => φ (x + t • u) := rfl
    rw [← hfun]
    refine hmul.congr_deriv ?_
    simp only [Dφ, Hε, gε, zero_smul, add_zero]
  have hibp : ∫ w, Dφ w ∂stdGauss d = ∫ w, φ w * inner ℝ u w ∂stdGauss d :=
    gauss_directional_ibp hK hφ_cont hDφ_cont hφ_bd hDφ_bd hder_φ
  have hint_t1 : Integrable (fun w => smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u) (stdGauss d) :=
    Integrable.of_bound (((hψ'_cont.mul continuous_const).mul (hgε_cont.inner continuous_const)).aestronglyMeasurable)
      ((3 / L) * K) (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, abs_mul]
        have heu : |inner ℝ e u| ≤ 1 := by
          calc |inner ℝ e u| ≤ ‖e‖ * ‖u‖ := abs_real_inner_le_norm e u
            _ ≤ 1 * 1 := mul_le_mul he hu (norm_nonneg u) zero_le_one
            _ = 1 := one_mul 1
        calc |smoothBumpDeriv L (inner ℝ e w)| * |inner ℝ e u| * |inner ℝ (gε w) u|
            ≤ (3 / L) * 1 * K := mul_le_mul (mul_le_mul (smoothBump_properties hL_pos _).2.2.2.2.2 heu
                (abs_nonneg _) (by positivity)) (hgu_bd w) (abs_nonneg _) (by positivity)
          _ = (3 / L) * K := by ring)
  have hint_t2 : Integrable (fun w => smoothBump L (inner ℝ e w) * Hε w) (stdGauss d) :=
    Integrable.of_bound (hψ_cont.mul hhm.2.2.1).aestronglyMeasurable (K / ε)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (smoothBump_properties hL_pos _).2.1]
        have hH : |Hε w| ≤ K / ε := by
          calc |Hε w| ≤ K * ‖u‖ ^ 2 / ε := hhm.2.1 w
            _ ≤ K * 1 ^ 2 / ε := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
                (pow_le_pow_left₀ (norm_nonneg u) hu 2) hK) hε0.le
            _ = K / ε := by ring
        calc smoothBump L (inner ℝ e w) * |Hε w| ≤ 1 * (K / ε) :=
              mul_le_mul (smoothBump_properties hL_pos _).2.2.1 hH (abs_nonneg _) zero_le_one
          _ = K / ε := one_mul _)
  have hint_rhs : Integrable (fun w => φ w * inner ℝ u w) (stdGauss d) :=
    Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul K)
      (((hψ_cont.mul (hgε_cont.inner continuous_const)).mul (innerSL ℝ u).continuous).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, pow_one]
        have h1 : |φ w| ≤ K := by
          dsimp [φ]; rw [abs_mul, abs_of_nonneg (smoothBump_properties hL_pos _).2.1]
          exact le_trans (mul_le_mul (smoothBump_properties hL_pos _).2.2.1 (hgu_bd w) (abs_nonneg _) zero_le_one) (by linarith)
        have h2 : |inner ℝ u w| ≤ 1 + ‖w‖ := by
          have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
        exact mul_le_mul h1 h2 (abs_nonneg _) hK)
  have hmain : ∫ w, smoothBump L (inner ℝ e w) * Hε w ∂stdGauss d =
      ∫ w, (φ w * inner ℝ u w - smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u) ∂stdGauss d := by
    rw [integral_sub hint_rhs hint_t1]
    have hadd : ∫ w, Dφ w ∂stdGauss d =
        (∫ w, smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u ∂stdGauss d) +
          ∫ w, smoothBump L (inner ℝ e w) * Hε w ∂stdGauss d := integral_add hint_t1 hint_t2
    linarith
  rw [hmain]
  -- Support is contained in `A = {w | L ≤ |inner ℝ e w|}`, and integrand has magnitude `≤ K * (|⟨u, w⟩| + 2)`!
  let A : Set (EuclideanSpace ℝ (Fin d)) := {w | L ≤ |inner ℝ e w|}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (innerSL ℝ e).continuous.measurable)
  have hdom_pt : ∀ w,
      φ w * inner ℝ u w - smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u ≤
        A.indicator (fun w => K * (|inner ℝ u w| + 2)) w := fun w => by
    by_cases hw : w ∈ A
    · simp only [Set.indicator, hw, ↓reduceIte]
      have h1 : |φ w * inner ℝ u w| ≤ K * |inner ℝ u w| := by
        dsimp [φ]; rw [abs_mul, abs_mul, abs_of_nonneg (smoothBump_properties hL_pos _).2.1]
        have hle1 : smoothBump L (inner ℝ e w) * |inner ℝ (gε w) u| ≤ K :=
          le_trans (mul_le_mul (smoothBump_properties hL_pos _).2.2.1 (hgu_bd w) (abs_nonneg _) zero_le_one) (by linarith)
        exact mul_le_mul_of_nonneg_right hle1 (abs_nonneg _)
      have h2 : |smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u| ≤ 2 * K := by
        rw [abs_mul, abs_mul]
        have heu : |inner ℝ e u| ≤ 1 := by
          calc |inner ℝ e u| ≤ ‖e‖ * ‖u‖ := abs_real_inner_le_norm e u
            _ ≤ 1 * 1 := mul_le_mul he hu (norm_nonneg u) zero_le_one
            _ = 1 := one_mul 1
        have h3L : 3 / L ≤ 2 := by rw [div_le_iff₀ hL_pos]; linarith
        calc |smoothBumpDeriv L (inner ℝ e w)| * |inner ℝ e u| * |inner ℝ (gε w) u|
            ≤ 2 * 1 * K := mul_le_mul (mul_le_mul (le_trans (smoothBump_properties hL_pos _).2.2.2.2.2 h3L) heu
                (abs_nonneg _) (by norm_num)) (hgu_bd w) (abs_nonneg _) (by norm_num)
          _ = 2 * K := by ring
      linarith [(abs_le.mp h1).2, (abs_le.mp h2).1]
    · simp only [Set.indicator, hw, ↓reduceIte]
      have hlt : |inner ℝ e w| ≤ L := le_of_not_ge hw
      have h0 := (smoothBump_properties hL_pos (inner ℝ e w)).2.2.2.1 hlt
      simp [φ, h0.1, h0.2]
  have hint_sq : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (K * (|inner ℝ u w| + 2)) ^ 2) (stdGauss d) := by
    refine Integrable.mono' ((integrable_pow_one_add_norm d 2).const_mul (4 * K ^ 2))
      ((continuous_const.mul ((continuous_abs.comp (innerSL ℝ u).continuous).add continuous_const)).pow 2).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have h1 : |inner ℝ u w| + 2 ≤ 2 * (1 + ‖w‖) := by
      have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
    calc (K * (|inner ℝ u w| + 2)) ^ 2 ≤ (K * (2 * (1 + ‖w‖))) ^ 2 :=
          pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left h1 hK) 2
      _ = 4 * K ^ 2 * (1 + ‖w‖) ^ 2 := by ring
  have hI2 : ∫ w, (K * (|inner ℝ u w| + 2)) ^ 2 ∂stdGauss d ≤ 10 * K ^ 2 := by
    have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
        (K * (|inner ℝ u w| + 2)) ^ 2 ≤ K ^ 2 * (2 * (inner ℝ u w) ^ 2 + 8) := fun w => by
      have h1 : (|inner ℝ u w| + 2) ^ 2 ≤ 2 * (inner ℝ u w) ^ 2 + 8 := by
        nlinarith [sq_nonneg (|inner ℝ u w| - 2), sq_abs (inner ℝ u w)]
      rw [mul_pow]; exact mul_le_mul_of_nonneg_left h1 (sq_nonneg K)
    have hint_u2 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ u w) ^ 2) (stdGauss d) :=
      Integrable.mono' (integrable_pow_one_add_norm d 2) ((innerSL ℝ u).continuous.pow 2).measurable.aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
          rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h1 2)
    calc ∫ w, (K * (|inner ℝ u w| + 2)) ^ 2 ∂stdGauss d
        ≤ ∫ w, K ^ 2 * (2 * (inner ℝ u w) ^ 2 + 8) ∂stdGauss d :=
          integral_mono hint_sq (((hint_u2.const_mul 2).add (integrable_const 8)).const_mul _) hpt
      _ = K ^ 2 * (2 * (∫ w, (inner ℝ u w) ^ 2 ∂stdGauss d) + 8) := by
          rw [integral_const_mul, integral_add (hint_u2.const_mul 2) (integrable_const 8),
            integral_const_mul, integral_const, probReal_univ, one_smul]
      _ = K ^ 2 * (2 * ‖u‖ ^ 2 + 8) := by rw [stdGauss_integral_inner_sq u]
      _ ≤ 10 * K ^ 2 := by nlinarith [sq_nonneg K, show ‖u‖ ^ 2 ≤ 1 by nlinarith [norm_nonneg u]]
  have hcs := integral_indicator_le_sqrt_mul (μ := stdGauss d)
    (f := fun w : EuclideanSpace ℝ (Fin d) => K * (|inner ℝ u w| + 2))
    (measurable_const.mul ((continuous_abs.measurable.comp (innerSL ℝ u).continuous.measurable).add measurable_const))
    (fun _ => by positivity) hint_sq hA_meas
  have hprob := stdGauss_prob_inner_ge he hL_pos.le
  have hint_ind : Integrable (A.indicator fun w : EuclideanSpace ℝ (Fin d) => K * (|inner ℝ u w| + 2)) (stdGauss d) :=
    (Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (2 * K))
      (show Continuous fun w : EuclideanSpace ℝ (Fin d) => K * (|inner ℝ u w| + 2) by fun_prop).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_one]
        have h1 : |inner ℝ u w| ≤ ‖w‖ := le_trans (abs_real_inner_le_norm u w) (by nlinarith [norm_nonneg w, hu])
        nlinarith [norm_nonneg w, hK])).indicator hA_meas
  calc ∫ w, (φ w * inner ℝ u w - smoothBumpDeriv L (inner ℝ e w) * inner ℝ e u * inner ℝ (gε w) u) ∂stdGauss d
      ≤ ∫ w, A.indicator (fun w => K * (|inner ℝ u w| + 2)) w ∂stdGauss d :=
        integral_mono (hint_rhs.sub hint_t1) hint_ind hdom_pt
    _ ≤ Real.sqrt ((∫ w, (K * (|inner ℝ u w| + 2)) ^ 2 ∂stdGauss d) * (stdGauss d A).toReal) := hcs
    _ ≤ Real.sqrt ((10 * K ^ 2) * (2 * Real.exp (-L ^ 2 / 2))) :=
        Real.sqrt_le_sqrt (mul_le_mul hI2 hprob ENNReal.toReal_nonneg (by positivity))
    _ ≤ Real.sqrt ((8 * K * Real.exp (-L ^ 2 / 4)) ^ 2) := by
        refine Real.sqrt_le_sqrt ?_
        have hexp : Real.exp (-L ^ 2 / 2) = Real.exp (-L ^ 2 / 4) ^ 2 := by
          rw [pow_two (Real.exp _), ← Real.exp_add]; congr 1; ring
        rw [hexp]; nlinarith [sq_nonneg K, sq_nonneg (Real.exp (-L ^ 2 / 4))]
    _ = 8 * K * Real.exp (-L ^ 2 / 4) := Real.sqrt_sq (by positivity)

/-- Dimension-free shifted Gaussian Hessian upper bound (Section 6.3):
for convex `K`-Lipschitz `l`, `L ≥ 40`, `‖z‖ ≤ 10 / L^2`, and unit `u`,
`gaussHessBilin l z u u ≤ 2 * gaussHessBilin l 0 u u + 8 * K * exp(-L^2 / 16)`. -/
theorem gaussHessBilin_shift_le_two_mul {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K L : ℝ} (hK : 0 ≤ K) (hL : 40 ≤ L)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    (hconv : ConvexOn ℝ Set.univ l)
    {z u : EuclideanSpace ℝ (Fin d)} (hz : ‖z‖ ≤ 10 / L ^ 2) (hu : ‖u‖ ≤ 1) :
    gaussHessBilin l z u u ≤ 2 * gaussHessBilin l 0 u u + 8 * K * Real.exp (-L ^ 2 / 16) := by
  by_cases hz0 : z = 0
  · subst hz0
    have hnn := gaussHessBilin_nonneg_of_convex (hasPolyGrowth_of_lipschitz hK hlip) hconv 0 u
    linarith [mul_nonneg (by positivity : 0 ≤ 8 * K) (Real.exp_pos (-L ^ 2 / 16)).le]
  have hzn_pos : 0 < ‖z‖ := norm_pos_iff.mpr hz0
  let e : EuclideanSpace ℝ (Fin d) := ‖z‖⁻¹ • z
  have he : ‖e‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hzn_pos), inv_mul_cancel₀ hzn_pos.ne']
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
  have hε_pos : ∀ n, 0 < ε n := fun n => by dsimp [ε]; positivity
  have hε_le1 : ∀ n, ε n ≤ 1 := fun n => by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
  -- Prove for each mollification `l_n = gaussMollify l (ε n)` first!
  have hstep : ∀ n : ℕ,
      gaussHessBilin (gaussMollify l (ε n)) z u u ≤
        2 * gaussHessBilin (gaussMollify l (ε n)) 0 u u + 8 * K * Real.exp (-L ^ 2 / 16) := by
    intro n
    have hhm_z := gaussMollify_hess_eq_integral hK hlip (hε_pos n) (hε_le1 n) z u
    have hhm_0 := gaussMollify_hess_eq_integral hK hlip (hε_pos n) (hε_le1 n) 0 u
    let Hn : EuclideanSpace ℝ (Fin d) → ℝ := fun x =>
      ((ε n)⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε n • y)) ((ε n)⁻¹ • x) u u
    have hHn_nn : ∀ x, 0 ≤ Hn x := fun x => by
      dsimp [Hn]
      have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos (hε_pos n)]; exact hε_le1 n)
      have hcs : ConvexOn ℝ Set.univ (fun y => l (ε n • y)) := by
        refine ⟨convex_univ, fun a _ b _ s t hs ht hst => ?_⟩
        dsimp only
        rw [show ε n • (s • a + t • b) = s • (ε n • a) + t • (ε n • b) by
          rw [smul_add, smul_comm (ε n) s a, smul_comm (ε n) t b]]
        exact hconv.2 (Set.mem_univ _) (Set.mem_univ _) hs ht hst
      exact mul_nonneg (sq_nonneg _) (gaussHessBilin_nonneg_of_convex hsp hcs _ u)
    rw [hhm_z.2.2.2, hhm_0.2.2.2]
    simp only [zero_add]
    let B : Set (EuclideanSpace ℝ (Fin d)) := {w | |inner ℝ e (z + w)| < 2 * L}
    have hB_meas : MeasurableSet B :=
      measurableSet_lt (continuous_abs.measurable.comp ((innerSL ℝ e).continuous.comp
        (continuous_const.add continuous_id)).measurable) measurable_const
    have hint_Hn : Integrable (fun w => Hn (z + w)) (stdGauss d) :=
      Integrable.of_bound (hhm_z.2.2.1.comp (continuous_const.add continuous_id)).aestronglyMeasurable
        (K * ‖u‖ ^ 2 / ε n) (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs]; exact hhm_z.2.1 _)
    have hint_Hn0 : Integrable Hn (stdGauss d) :=
      Integrable.of_bound hhm_z.2.2.1.aestronglyMeasurable
        (K * ‖u‖ ^ 2 / ε n) (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs]; exact hhm_z.2.1 _)
    -- Split `Hn (z + w) = B.indicator (Hn (z + ·)) w + Bᶜ.indicator (Hn (z + ·)) w`!
    have hsplit : ∫ w, Hn (z + w) ∂stdGauss d =
        (∫ w, B.indicator (fun w => Hn (z + w)) w ∂stdGauss d) +
          ∫ w, Bᶜ.indicator (fun w => Hn (z + w)) w ∂stdGauss d := by
      rw [← integral_add (hint_Hn.indicator hB_meas) (hint_Hn.indicator hB_meas.compl)]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      by_cases hw : w ∈ B <;> simp [Set.indicator, hw]
    rw [hsplit]
    -- Part A: On `B`, change variables `y = z + w` via `integral_stdGauss_eq_volume` -> density ratio `≤ 2`!
    have hPartA : ∫ w, B.indicator (fun w => Hn (z + w)) w ∂stdGauss d ≤ 2 * ∫ y, Hn y ∂stdGauss d := by
      rw [integral_stdGauss_eq_volume, integral_stdGauss_eq_volume]
      have htr := integral_add_left_eq_self (μ := volume)
        (fun y : EuclideanSpace ℝ (Fin d) =>
          (if |inner ℝ e y| < 2 * L then Hn y else 0) * stdGaussDensity d (y - z)) z
      have hrew_L : ∫ w, stdGaussDensity d w • B.indicator (fun w => Hn (z + w)) w ∂volume =
          ∫ y, (if |inner ℝ e y| < 2 * L then Hn y else 0) * stdGaussDensity d (y - z) ∂volume := by
        rw [← htr]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        dsimp only [B]
        rw [add_sub_cancel_left, smul_eq_mul]
        by_cases h : |inner ℝ e (z + w)| < 2 * L
        · simp [Set.indicator, mul_comm]
        · simp [Set.indicator, h]
      rw [hrew_L]
      have hdens_ratio : ∀ y : EuclideanSpace ℝ (Fin d), |inner ℝ e y| < 2 * L →
          stdGaussDensity d (y - z) ≤ 2 * stdGaussDensity d y := fun y hy => by
        unfold stdGaussDensity
        rw [mul_left_comm (2 : ℝ)]
        refine mul_le_mul_of_nonneg_left ?_ (Real.rpow_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi) _)
        have hsq_diff : -‖y - z‖ ^ 2 / 2 = -‖y‖ ^ 2 / 2 + (inner ℝ z y - ‖z‖ ^ 2 / 2) := by
          rw [norm_sub_sq_real, real_inner_comm z y]; ring
        rw [hsq_diff, Real.exp_add, mul_comm (2 : ℝ) (Real.exp (-‖y‖ ^ 2 / 2))]
        refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
        have hzy : inner ℝ z y ≤ 2 * L * ‖z‖ := by
          have heq : inner ℝ z y = ‖z‖ * inner ℝ e y := by
            dsimp [e]; rw [inner_smul_left, RCLike.conj_to_real]; field_simp [hzn_pos.ne']
          rw [heq]
          have h1 : inner ℝ e y ≤ 2 * L := le_trans (le_abs_self _) hy.le
          nlinarith [norm_nonneg z]
        have hexp_le : inner ℝ z y - ‖z‖ ^ 2 / 2 ≤ 1 / 2 := by
          have h1 : 2 * L * ‖z‖ ≤ 20 / L := by
            have := mul_le_mul_of_nonneg_left hz (by positivity : 0 ≤ 2 * L)
            have hcancel : 2 * L * (10 / L ^ 2) = 20 / L := by field_simp [(by linarith : L ≠ 0)]; ring
            linarith
          have h2 : 20 / L ≤ 1 / 2 := by rw [div_le_iff₀ (by linarith)]; linarith
          linarith [sq_nonneg ‖z‖]
        calc Real.exp (inner ℝ z y - ‖z‖ ^ 2 / 2) ≤ Real.exp (1 / 2) := Real.exp_le_exp.mpr hexp_le
          _ ≤ 2 := by
              have hsq : Real.exp (1 / 2 : ℝ) ^ 2 ≤ 2 ^ 2 := by
                rw [← Real.exp_nat_mul]; norm_num
                have h27 : Real.exp 1 ≤ 3 := by linarith [Real.exp_one_lt_d9]
                linarith
              nlinarith [Real.exp_pos (1 / 2 : ℝ)]
      have hint_vol0 : Integrable (fun y => stdGaussDensity d y • Hn y) volume := by
        have h1 := (integrable_withDensity_iff (continuous_stdGaussDensity d).measurable.ennreal_ofReal
          (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).mp (stdGauss_eq_withDensity d ▸ hint_Hn0)
        exact h1.congr (Filter.Eventually.of_forall fun y => by
          dsimp only
          rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d y), smul_eq_mul, mul_comm])
      rw [← integral_const_mul]
      refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun y => by
        dsimp only
        split_ifs <;> exact mul_nonneg (by first | exact hHn_nn y | exact le_rfl) (stdGaussDensity_nonneg d _))
        (hint_vol0.const_mul 2) (Filter.Eventually.of_forall fun y => ?_)
      dsimp only
      rw [smul_eq_mul]
      split_ifs with hy
      · have h1 := mul_le_mul_of_nonneg_left (hdens_ratio y hy) (hHn_nn y)
        linarith
      · rw [zero_mul]; exact mul_nonneg (by positivity) (mul_nonneg (stdGaussDensity_nonneg d y) (hHn_nn y))
    -- Part B: On `Bᶜ`, `|⟨e, w⟩| ≥ 2 L - ‖z‖ ≥ L`, so apply `gaussMollify_hess_bump_tail_le` to `l_shift(x) = l(z + x)` at `L/2`!
    have hPartB : ∫ w, Bᶜ.indicator (fun w => Hn (z + w)) w ∂stdGauss d ≤ 8 * K * Real.exp (-L ^ 2 / 16) := by
      let l_shift : EuclideanSpace ℝ (Fin d) → ℝ := fun x => l (z + x)
      have hls_lip : ∀ x y, |l_shift x - l_shift y| ≤ K * ‖x - y‖ := fun x y => by
        dsimp [l_shift]; simpa [add_sub_add_left_eq_sub] using hlip (z + x) (z + y)
      have htail := gaussMollify_hess_bump_tail_le hK hls_lip (hε_pos n) (hε_le1 n) (L := L / 2)
        (by linarith) (by linarith [he]) hu
      have hH_eq : ∀ w : EuclideanSpace ℝ (Fin d),
          ((ε n)⁻¹) ^ 2 * gaussHessBilin (fun y => l_shift (ε n • y)) ((ε n)⁻¹ • w) u u = Hn (z + w) := fun w => by
        dsimp [Hn, l_shift, gaussHessBilin]
        congr 1
        refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
        dsimp only
        congr 2
        calc z + ε n • ((ε n)⁻¹ • w + x)
            = z + (w + ε n • x) := by
                rw [smul_add, smul_smul, mul_inv_cancel₀ (hε_pos n).ne', one_smul]
          _ = (z + w) + ε n • x := by abel
          _ = ε n • ((ε n)⁻¹ • (z + w) + x) := by
                rw [smul_add, smul_smul, mul_inv_cancel₀ (hε_pos n).ne', one_smul]
      have hpt_B : ∀ w : EuclideanSpace ℝ (Fin d),
          Bᶜ.indicator (fun w => Hn (z + w)) w ≤ smoothBump (L / 2) (inner ℝ e w) * Hn (z + w) := fun w => by
        by_cases hw : w ∈ Bᶜ
        · simp only [Set.indicator, hw, ↓reduceIte]
          have hge : 2 * L ≤ |inner ℝ e (z + w)| := not_lt.mp hw
          have hzn_le : ‖z‖ ≤ L := by
            have h1 : 10 / L ^ 2 ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
            linarith
          have hw_ge : 2 * (L / 2) ≤ |inner ℝ e w| := by
            have htri : |inner ℝ e (z + w)| ≤ |inner ℝ e z| + |inner ℝ e w| := by
              rw [inner_add_right]; exact abs_add_le _ _
            have hez : |inner ℝ e z| ≤ ‖z‖ := by
              calc |inner ℝ e z| ≤ ‖e‖ * ‖z‖ := abs_real_inner_le_norm e z
                _ = ‖z‖ := by rw [he, one_mul]
            linarith
          rw [(smoothBump_properties (by linarith : 0 < L / 2) (inner ℝ e w)).2.2.2.2.1 hw_ge, one_mul]
        · simp only [Set.indicator, hw, ↓reduceIte]
          exact mul_nonneg (smoothBump_properties (by linarith : 0 < L / 2) _).2.1 (hHn_nn _)
      have hbump_int : Integrable (fun w => smoothBump (L / 2) (inner ℝ e w) * Hn (z + w)) (stdGauss d) :=
        Integrable.mono' (hint_Hn.abs)
          (((continuous_iff_continuousAt.mpr fun t => (smoothBump_properties (by linarith : 0 < L / 2) t).1.continuousAt).comp
            (innerSL ℝ e).continuous).mul (hhm_z.2.2.1.comp (continuous_const.add continuous_id))).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (smoothBump_properties (by linarith : 0 < L / 2) _).2.1]
            exact mul_le_of_le_one_left (abs_nonneg _) (smoothBump_properties (by linarith : 0 < L / 2) _).2.2.1)
      calc ∫ w, Bᶜ.indicator (fun w => Hn (z + w)) w ∂stdGauss d
          ≤ ∫ w, smoothBump (L / 2) (inner ℝ e w) * Hn (z + w) ∂stdGauss d :=
            integral_mono (hint_Hn.indicator hB_meas.compl) hbump_int hpt_B
        _ ≤ 8 * K * Real.exp (-(L / 2) ^ 2 / 4) := by
            simp_rw [← hH_eq]; exact htail
        _ = 8 * K * Real.exp (-L ^ 2 / 16) := by congr 2; ring
    linarith
  -- Pass `n → ∞` on both `gaussHessBilin (gaussMollify l (ε n)) z u u` and `... 0 u u`!
  have htend_at : ∀ x : EuclideanSpace ℝ (Fin d),
      Tendsto (fun n => gaussHessBilin (gaussMollify l (ε n)) x u u) atTop (nhds (gaussHessBilin l x u u)) := fun x => by
    unfold gaussHessBilin
    obtain ⟨hlm, Cl, kl, hCl, hlb⟩ := hl_poly
    let C0 := K * Real.sqrt d
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (|l (x + w)| + C0) * |inner ℝ u w * inner ℝ u w - inner ℝ u u|) (stdGauss d) := by
      refine Integrable.mono'
        ((integrable_pow_one_add_norm d (kl + 2)).const_mul ((Cl * (1 + ‖x‖) ^ kl + C0) * (2 * ‖u‖ * ‖u‖)))
        (((continuous_abs.measurable.comp (hlm.comp (continuous_const.add continuous_id).measurable)).add measurable_const).mul
          (continuous_abs.measurable.comp
            (((innerSL ℝ u).continuous.mul (innerSL ℝ u).continuous).sub continuous_const).measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
      have htri : 1 + ‖x + w‖ ≤ (1 + ‖x‖) * (1 + ‖w‖) := by
        have := norm_add_le x w; nlinarith [norm_nonneg x, norm_nonneg w]
      have h1 : |l (x + w)| + C0 ≤ (Cl * (1 + ‖x‖) ^ kl + C0) * (1 + ‖w‖) ^ kl := by
        have ha : |l (x + w)| ≤ Cl * (1 + ‖x‖) ^ kl * (1 + ‖w‖) ^ kl := by
          calc |l (x + w)| ≤ Cl * (1 + ‖x + w‖) ^ kl := hlb _
            _ ≤ Cl * ((1 + ‖x‖) * (1 + ‖w‖)) ^ kl :=
                mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri kl) hCl
            _ = Cl * (1 + ‖x‖) ^ kl * (1 + ‖w‖) ^ kl := by rw [mul_pow]; ring
        have hge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kl := one_le_pow₀ (by linarith [norm_nonneg w])
        nlinarith [show 0 ≤ C0 by positivity]
      have h2 : |inner ℝ u w * inner ℝ u w - inner ℝ u u| ≤ (2 * ‖u‖ * ‖u‖) * (1 + ‖w‖) ^ 2 := by
        calc |inner ℝ u w * inner ℝ u w - inner ℝ u u|
            ≤ |inner ℝ u w * inner ℝ u w| + |inner ℝ u u| := abs_sub _ _
          _ ≤ (‖u‖ * ‖w‖) * (‖u‖ * ‖w‖) + ‖u‖ * ‖u‖ := by
              rw [abs_mul]
              exact add_le_add (mul_le_mul (abs_real_inner_le_norm u w) (abs_real_inner_le_norm u w)
                (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm u u)
          _ ≤ (2 * ‖u‖ * ‖u‖) * (1 + ‖w‖) ^ 2 := by
              have : 0 ≤ ‖u‖ * ‖u‖ := by positivity
              nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
      rw [pow_add]; linarith [mul_le_mul h1 h2 (abs_nonneg _) (by positivity)]
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (|l (x + w)| + C0) * |inner ℝ u w * inner ℝ u w - inner ℝ u u|)
      (fun n => (((hasPolyGrowth_of_lipschitz hK (gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n))).1.comp
        (continuous_const.add continuous_id).measurable).mul
        (((innerSL ℝ u).continuous.mul (innerSL ℝ u).continuous).sub continuous_const).measurable).aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul]
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have h1 := gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) (x + w)
        have h2 : |gaussMollify l (ε n) (x + w)| ≤ |l (x + w)| + ε n * C0 := by
          dsimp [C0]; linarith [abs_sub_abs_le_abs_sub (gaussMollify l (ε n) (x + w)) (l (x + w))]
        nlinarith [hε_le1 n, show 0 ≤ C0 by positivity])
      (Filter.Eventually.of_forall fun w => by
        have hlim : Tendsto (fun n => gaussMollify l (ε n) (x + w)) atTop (nhds (l (x + w))) := by
          rw [Metric.tendsto_atTop]
          intro δ hδ
          obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
          refine ⟨N, fun n hn' => ?_⟩
          rw [Real.dist_eq]
          refine lt_of_le_of_lt (gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) (x + w)) ?_
          have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hδ).mp h2
          dsimp [ε, C0]
          rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]
          linarith
        exact hlim.mul_const _)
  exact le_of_tendsto_of_tendsto (htend_at z)
    (((htend_at 0).const_mul 2).add tendsto_const_nhds) (Filter.Eventually.of_forall hstep)

/-- Symmetric lower bound corollary: `gaussHessBilin l z u u ≥ (1/2) gaussHessBilin l 0 u u - 4 K exp(-L^2 / 16)`. -/
theorem gaussHessBilin_shift_ge_half_mul {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K L : ℝ} (hK : 0 ≤ K) (hL : 40 ≤ L)
    (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    (hconv : ConvexOn ℝ Set.univ l)
    {z u : EuclideanSpace ℝ (Fin d)} (hz : ‖z‖ ≤ 10 / L ^ 2) (hu : ‖u‖ ≤ 1) :
    (1 / 2 : ℝ) * gaussHessBilin l 0 u u - 4 * K * Real.exp (-L ^ 2 / 16) ≤ gaussHessBilin l z u u := by
  let l' : EuclideanSpace ℝ (Fin d) → ℝ := fun x => l (z + x)
  have hl'_lip : ∀ x y, |l' x - l' y| ≤ K * ‖x - y‖ := fun x y => by
    dsimp [l']; simpa [add_sub_add_left_eq_sub] using hlip (z + x) (z + y)
  have hl'_conv : ConvexOn ℝ Set.univ l' := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    dsimp [l']
    rw [show z + (a • x + b • y) = a • (z + x) + b • (z + y) by
      calc z + (a • x + b • y) = (a + b) • z + (a • x + b • y) := by rw [hab, one_smul]
        _ = a • (z + x) + b • (z + y) := by rw [add_smul, smul_add, smul_add]; abel]
    exact hconv.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
  have h1 := gaussHessBilin_shift_le_two_mul hK hL hl'_lip hl'_conv (z := -z) (by simpa using hz) hu
  have heq1 : gaussHessBilin l' (-z) u u = gaussHessBilin l 0 u u := by
    unfold gaussHessBilin; simp [l']
  have heq2 : gaussHessBilin l' 0 u u = gaussHessBilin l z u u := by
    unfold gaussHessBilin; simp [l']
  rw [heq1, heq2] at h1
  linarith

/-- Second-order Taylor lower bound for a `C²` scalar function `φ` on `[0, lam]`:
if `φ'(s) = ψ(s)`, `ψ'(s) = η(s) ≥ m` on `[0, lam]`, then `φ(lam) ≥ φ(0) + lam * ψ(0) + (lam^2 / 2) * m`. -/
private lemma taylor_second_lower {φ ψ η : ℝ → ℝ} {lam m : ℝ} (hlam : 0 ≤ lam)
    (h1 : ∀ s ∈ Set.Icc 0 lam, HasDerivAt φ (ψ s) s)
    (h2 : ∀ s ∈ Set.Icc 0 lam, HasDerivAt ψ (η s) s)
    (hη : ∀ s ∈ Set.Icc 0 lam, m ≤ η s) :
    φ 0 + lam * ψ 0 + (lam ^ 2 / 2) * m ≤ φ lam := by
  let g : ℝ → ℝ := fun s => φ s - (φ 0 + s * ψ 0 + (s ^ 2 / 2) * m)
  let g' : ℝ → ℝ := fun s => ψ s - (ψ 0 + s * m)
  have hg' : ∀ s ∈ Set.Icc 0 lam, 0 ≤ g' s := fun s hs => by
    have hmono : MonotoneOn g' (Set.Icc 0 lam) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 lam) ?_ ?_ ?_
      · exact fun x hx => ((h2 x hx).sub ((hasDerivAt_const x (ψ 0)).add ((hasDerivAt_id x).mul_const m))).continuousAt.continuousWithinAt
      · exact fun x hx => ((h2 x (interior_subset hx)).sub ((hasDerivAt_const x (ψ 0)).add ((hasDerivAt_id x).mul_const m))).differentiableAt.differentiableWithinAt
      · intro x hx
        have hd : HasDerivAt g' (η x - m) x :=
          ((h2 x (interior_subset hx)).sub
            ((hasDerivAt_const x (ψ 0)).add ((hasDerivAt_id x).mul_const m))).congr_deriv (by ring)
        rw [hd.deriv]
        have := hη x (interior_subset hx)
        linarith
    have h0 : g' 0 = 0 := by simp [g']
    rw [← h0]; exact hmono ⟨le_rfl, hlam⟩ hs hs.1
  have hg_mono : MonotoneOn g (Set.Icc 0 lam) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 lam) ?_ ?_ ?_
    · exact fun x hx => ((h1 x hx).sub (((hasDerivAt_const x (φ 0)).add ((hasDerivAt_id x).mul_const (ψ 0))).add
        (((hasDerivAt_pow 2 x).div_const 2).mul_const m))).continuousAt.continuousWithinAt
    · exact fun x hx => ((h1 x (interior_subset hx)).sub (((hasDerivAt_const x (φ 0)).add ((hasDerivAt_id x).mul_const (ψ 0))).add
        (((hasDerivAt_pow 2 x).div_const 2).mul_const m))).differentiableAt.differentiableWithinAt
    · intro x hx
      have hd : HasDerivAt g (g' x) x :=
        ((h1 x (interior_subset hx)).sub (((hasDerivAt_const x (φ 0)).add ((hasDerivAt_id x).mul_const (ψ 0))).add
          (((hasDerivAt_pow 2 x).div_const 2).mul_const m))).congr_deriv (by
            dsimp [g']; norm_num)
      rw [hd.deriv]; exact hg' x (interior_subset hx)
  have h0 : g 0 = 0 := by simp [g]
  have hge := hg_mono ⟨le_rfl, hlam⟩ ⟨hlam, le_rfl⟩ hlam
  rw [h0] at hge
  dsimp [g] at hge; linarith

/-- **Focus Inequality (`eq:focus`, Section 6.3)**!
For any convex `K`-Lipschitz `l : ℝ^d → ℝ`, `L ≥ 40`, `0 < λ ≤ 1`, and `x` with `λ ‖x‖ ≤ 10 / L^2`:
`⟨gaussGrad l 0, x⟩ ≥ gaussSmooth l 0 - l (-x) - 2 tr(gaussHessMat l 0) + (λ / 4) gaussHessBilin l 0 x x`
`  - (8 * d + 2 * λ * ‖x‖ ^ 2) * K * exp(-L^2 / 16)`. -/
theorem focus_ineq {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K L lam : ℝ} (hK : 0 ≤ K) (hL : 40 ≤ L) (hlam0 : 0 < lam) (hlam1 : lam ≤ 1)
    (hlip : ∀ a b, |l a - l b| ≤ K * ‖a - b‖)
    (hconv : ConvexOn ℝ Set.univ l)
    {x : EuclideanSpace ℝ (Fin d)} (hx : lam * ‖x‖ ≤ 10 / L ^ 2) :
    gaussSmooth l 0 - l (-x) - 2 * (gaussHessMat l 0).trace +
        (lam / 4) * gaussHessBilin l 0 x x -
        (8 * (d : ℝ) + 2 * lam * ‖x‖ ^ 2) * K * Real.exp (-L ^ 2 / 16) ≤
      inner ℝ (gaussGrad l 0) x := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  let y : EuclideanSpace ℝ (Fin d) := -x
  have hy_norm : ‖y‖ = ‖x‖ := norm_neg x
  -- Step 1: Second-order Taylor lower bound on `s ↦ gaussSmooth l (s • y)` over `[0, lam]`!
  have htaylor : gaussSmooth l 0 + lam * inner ℝ (gaussGrad l 0) y +
      (lam ^ 2 / 4) * gaussHessBilin l 0 y y -
      2 * lam ^ 2 * ‖x‖ ^ 2 * K * Real.exp (-L ^ 2 / 16) ≤ gaussSmooth l (lam • y) := by
    by_cases hx0 : x = 0
    · subst hx0; simp [y, gaussHessBilin]
    have hxn_pos : 0 < ‖x‖ := norm_pos_iff.mpr hx0
    have hyn_pos : 0 < ‖y‖ := by rwa [hy_norm]
    let u : EuclideanSpace ℝ (Fin d) := ‖y‖⁻¹ • y
    have hu : ‖u‖ = 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hyn_pos), inv_mul_cancel₀ hyn_pos.ne']
    have hscale : ∀ z, gaussHessBilin l z y y = ‖y‖ ^ 2 * gaussHessBilin l z u u := fun z => by
      have hy_eq : y = ‖y‖ • u := by dsimp [u]; rw [smul_smul, mul_inv_cancel₀ hyn_pos.ne', one_smul]
      conv_lhs => rw [hy_eq]
      unfold gaussHessBilin
      rw [← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp only [inner_smul_left, inner_smul_right, RCLike.conj_to_real]; ring
    have hη_lb : ∀ s ∈ Set.Icc (0 : ℝ) lam,
        (1 / 2 : ℝ) * gaussHessBilin l 0 y y - 4 * ‖x‖ ^ 2 * K * Real.exp (-L ^ 2 / 16) ≤
          gaussHessBilin l (s • y) y y := fun s hs => by
      rw [hscale (s • y), hscale 0]
      have hsy_bd : ‖s • y‖ ≤ 10 / L ^ 2 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hs.1, hy_norm]
        exact le_trans (mul_le_mul_of_nonneg_right hs.2 (norm_nonneg x)) hx
      have h1 := gaussHessBilin_shift_ge_half_mul hK hL hlip hconv hsy_bd hu.le
      have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg ‖y‖)
      rw [hy_norm] at h2 ⊢
      linarith
    have hT := taylor_second_lower hlam0.le
      (φ := fun s => gaussSmooth l (s • y))
      (ψ := fun s => inner ℝ (gaussGrad l (s • y)) y)
      (η := fun s => gaussHessBilin l (s • y) y y)
      (fun s _ => by simpa using hasDerivAt_gaussSmooth_line hl_poly 0 y s)
      (fun s _ => by simpa using hasDerivAt_gaussGrad_line hl_poly 0 y s)
      hη_lb
    simp only [zero_smul] at hT
    linarith
  -- Step 2: Upper bound `gaussSmooth l (lam • y)` via convexity on mollifications `l_n = gaussMollify l (ε n)`!
  have hupper : gaussSmooth l (lam • y) ≤
      (1 - lam) * gaussSmooth l 0 + lam * l y + lam * (gaussHessMat l (lam • y)).trace := by
    let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
    have hε_pos : ∀ n, 0 < ε n := fun n => by dsimp [ε]; positivity
    have hε_le1 : ∀ n, ε n ≤ 1 := fun n => by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
    have hstep_n : ∀ n : ℕ,
        gaussSmooth (gaussMollify l (ε n)) (lam • y) ≤
          (1 - lam) * gaussSmooth (gaussMollify l (ε n)) 0 + lam * gaussMollify l (ε n) y +
            lam * (gaussHessMat (gaussMollify l (ε n)) (lam • y)).trace := by
      intro n
      let ln := gaussMollify l (ε n)
      let gn := gaussMollifyGrad l (ε n)
      have hln_lip := gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n)
      have hln_poly := hasPolyGrowth_of_lipschitz hK hln_lip
      have hln_conv := gaussMollify_convexOn hl_poly hconv (hε_pos n) (hε_le1 n)
      have hgn_cont := continuous_gaussMollifyGrad hl_poly (hε_pos n) (hε_le1 n)
      have hgn_poly : HasPolyGrowth (fun w => ‖gn w‖) :=
        ⟨hgn_cont.norm.measurable, K, 0, hK, fun w => by
          rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]; exact norm_gaussMollifyGrad_le hK hlip (hε_pos n) w⟩
      -- Supporting hyperplane inequality for convex `C¹` `ln`:
      -- `ln((1 - lam) • w + lam • y) ≥ ln(lam • y + w) - lam * ⟨gn(lam • y + w), w⟩`!
      have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
          ln (lam • y + w) ≤ (1 - lam) * ln w + lam * ln y + lam * inner ℝ (gn (lam • y + w)) w := fun w => by
        let p := lam • y + w
        let q := (1 - lam) • w + lam • y
        have hqp : q - p = -(lam • w) := by
          dsimp [p, q]; rw [sub_smul, one_smul]; abel
        -- Convexity: `ln(p + t(q - p)) ≤ (1 - t) ln(p) + t ln(q)` -> derivative at `t = 0` gives `⟨gn p, q - p⟩ ≤ ln q - ln p`!
        have hsupp : inner ℝ (gn p) (q - p) ≤ ln q - ln p := by
          have hder : HasDerivAt (fun t : ℝ => ln (p + t • (q - p))) (inner ℝ (gn p) (q - p)) (0 : ℝ) := by
            have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos (hε_pos n)]; exact hε_le1 n)
            have hline := hasDerivAt_gaussSmooth_line hsp ((ε n)⁻¹ • p) (q - p) 0
            have hlin : HasDerivAt (fun t : ℝ => (ε n)⁻¹ * t) (ε n)⁻¹ (0 : ℝ) := by
              simpa using (hasDerivAt_id (0 : ℝ)).const_mul (ε n)⁻¹
            have hc := (by simpa using hline : HasDerivAt (fun s => gaussSmooth (fun y => l (ε n • y))
                ((ε n)⁻¹ • p + s • (q - p))) _ ((ε n)⁻¹ * (0 : ℝ))).comp (0 : ℝ) hlin
            have hfun : (fun s => gaussSmooth (fun y => l (ε n • y)) ((ε n)⁻¹ • p + s • (q - p))) ∘
                (fun t : ℝ => (ε n)⁻¹ * t) = fun t : ℝ => ln (p + t • (q - p)) := by
              funext t
              simp only [Function.comp_def, ln, gaussMollify_eq_gaussSmooth l (hε_pos n).ne']
              congr 1; simp only [p, smul_add, smul_smul]
            rw [hfun] at hc
            refine hc.congr_deriv ?_
            dsimp [gn]
            rw [gaussMollifyGrad_eq_gaussGrad l (hε_pos n).ne' p, inner_smul_left, RCLike.conj_to_real]
            simp [mul_comm]
          have hsec : ∀ t : ℝ, 0 < t → t ≤ 1 → (ln (p + t • (q - p)) - ln p) / t ≤ ln q - ln p := fun t ht0 ht1 => by
            have hcomb : p + t • (q - p) = (1 - t) • p + t • q := by
              rw [smul_sub, sub_smul, one_smul]; abel
            have hc := hln_conv.2 (Set.mem_univ p) (Set.mem_univ q) (by linarith : (0 : ℝ) ≤ 1 - t) ht0.le (by ring)
            simp only [smul_eq_mul] at hc
            rw [hcomb, div_le_iff₀ ht0]; linarith
          have htend : Tendsto (fun m : ℕ => (ln (p + ((m : ℝ) + 1)⁻¹ • (q - p)) - ln p) / ((m : ℝ) + 1)⁻¹)
              atTop (nhds (inner ℝ (gn p) (q - p))) := by
            have hseq : Tendsto (fun m : ℕ => ((m : ℝ) + 1)⁻¹) atTop (nhdsWithin 0 (Set.Ioi 0)) :=
              tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
                (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds))
                (Filter.Eventually.of_forall fun m => by simp [Set.mem_Ioi]; positivity)
            exact (hder.tendsto_slope_zero_right.comp hseq).congr fun m => by simp [mul_comm]
          exact le_of_tendsto htend (Filter.Eventually.of_forall fun m =>
            hsec ((m : ℝ) + 1)⁻¹ (by positivity) (by rw [inv_le_one₀ (by positivity)]; linarith))
        have hconv_q : ln q ≤ (1 - lam) * ln w + lam * ln y := by
          have hc := hln_conv.2 (Set.mem_univ w) (Set.mem_univ y) (by linarith : (0 : ℝ) ≤ 1 - lam) hlam0.le (by ring)
          simpa [q, smul_eq_mul] using hc
        rw [hqp, inner_neg_right, inner_smul_right] at hsupp
        linarith
      -- Integrate `hpt` and identify `∫ ⟨gn (lam • y + w), w⟩ = (gaussHessMat ln (lam • y)).trace`!
      have htr_id : ∫ w, inner ℝ (gn (lam • y + w)) w ∂stdGauss d = (gaussHessMat ln (lam • y)).trace := by
        rw [Matrix.trace]
        simp only [Matrix.diag_apply, gaussHessMat, Matrix.of_apply]
        have hi_eq : ∀ i : Fin d,
            gaussHessBilin ln (lam • y) (EuclideanSpace.single i 1) (EuclideanSpace.single i 1) =
              ∫ w, gn (lam • y + w) i * w i ∂stdGauss d := fun i => by
          have h1 := gaussHessBilin_eq_integral_fderiv hln_poly hgn_cont hgn_poly
            (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) (lam • y)
            (EuclideanSpace.single i 1) (EuclideanSpace.single i 1)
          rw [h1]
          refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
          simp [gn, EuclideanSpace.inner_single_right, EuclideanSpace.inner_single_left]
        simp_rw [hi_eq]
        have hint_i : ∀ i : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) => gn (lam • y + w) i * w i) (stdGauss d) := fun i =>
          Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul K)
            (((EuclideanSpace.proj i).continuous.comp (hgn_cont.comp (continuous_const.add continuous_id))).mul
              (EuclideanSpace.proj i).continuous).measurable.aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, abs_mul, pow_one]
              have h1 : |gn (lam • y + w) i| ≤ K :=
                le_trans (by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (gn (lam • y + w)) i)
                  (norm_gaussMollifyGrad_le hK hlip (hε_pos n) _)
              have h2 : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
              nlinarith [mul_le_mul h1 h2 (abs_nonneg _) hK])
        rw [← integral_finsetSum Finset.univ fun i _ => hint_i i]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        dsimp only
        rw [EuclideanSpace.inner_eq_star_dotProduct]
        simp only [dotProduct, star_trivial]
        exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
      have hint_gw : Integrable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ (gn (lam • y + w)) w) (stdGauss d) :=
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul K)
          ((hgn_cont.comp (continuous_const.add continuous_id)).inner continuous_id).measurable.aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, pow_one]
            calc |inner ℝ (gn (lam • y + w)) w| ≤ ‖gn (lam • y + w)‖ * ‖w‖ := abs_real_inner_le_norm _ _
              _ ≤ K * ‖w‖ := mul_le_mul_of_nonneg_right (norm_gaussMollifyGrad_le hK hlip (hε_pos n) _) (norm_nonneg w)
              _ ≤ K * (1 + ‖w‖) := by nlinarith)
      have hint_l0 : Integrable ln (stdGauss d) := by simpa using integrable_hasPolyGrowth_shift hln_poly 0
      have hint_ly : Integrable (fun w => ln (lam • y + w)) (stdGauss d) := integrable_hasPolyGrowth_shift hln_poly (lam • y)
      have hint_12 : Integrable (fun w => (1 - lam) * ln w + lam * ln y) (stdGauss d) :=
        (hint_l0.const_mul _).add (integrable_const _)
      dsimp [gaussSmooth]
      simp only [zero_add]
      calc ∫ w, ln (lam • y + w) ∂stdGauss d
          ≤ ∫ w, ((1 - lam) * ln w + lam * ln y + lam * inner ℝ (gn (lam • y + w)) w) ∂stdGauss d :=
            integral_mono hint_ly (hint_12.add (hint_gw.const_mul _)) hpt
        _ = (1 - lam) * (∫ w, ln w ∂stdGauss d) + lam * ln y + lam * ∫ w, inner ℝ (gn (lam • y + w)) w ∂stdGauss d := by
            rw [integral_add hint_12 (hint_gw.const_mul _),
              integral_add (hint_l0.const_mul _) (integrable_const _),
              integral_const_mul (1 - lam), integral_const, probReal_univ, one_smul, integral_const_mul lam]
        _ = (1 - lam) * (∫ w, ln w ∂stdGauss d) + lam * ln y + lam * (gaussHessMat ln (lam • y)).trace := by
            rw [htr_id]
    -- Pass `n → ∞` via uniform convergence `|gaussMollify l (ε n) - l| ≤ ε n * K * √d`!
    have htend_sm : ∀ z : EuclideanSpace ℝ (Fin d),
        Tendsto (fun n => gaussSmooth (gaussMollify l (ε n)) z) atTop (nhds (gaussSmooth l z)) := fun z => by
      rw [Metric.tendsto_atTop]
      intro δ hδ
      let C0 := K * Real.sqrt d
      obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
      refine ⟨N, fun n hn' => ?_⟩
      rw [Real.dist_eq]
      dsimp [gaussSmooth]
      have hint1 := integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hK (gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n))) z
      have hint2 := integrable_hasPolyGrowth_shift hl_poly z
      rw [← integral_sub hint1 hint2]
      calc |∫ w, (gaussMollify l (ε n) (z + w) - l (z + w)) ∂stdGauss d|
          ≤ ∫ w, |gaussMollify l (ε n) (z + w) - l (z + w)| ∂stdGauss d := abs_integral_le_integral_abs
        _ ≤ ∫ _w, (ε n * C0) ∂stdGauss d := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
            (Filter.Eventually.of_forall fun w => by
              have := gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) (z + w); dsimp [C0]; linarith)
        _ = ε n * C0 := by rw [integral_const, probReal_univ, one_smul]
        _ < δ := by
            have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
            have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
            have h3 := (div_lt_iff₀ hδ).mp h2
            dsimp [ε]; rw [inv_mul_lt_iff₀ (by positivity)]; linarith
    have htend_pt : Tendsto (fun n => gaussMollify l (ε n) y) atTop (nhds (l y)) := by
      rw [Metric.tendsto_atTop]
      intro δ hδ
      let C0 := K * Real.sqrt d
      obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
      refine ⟨N, fun n hn' => ?_⟩
      rw [Real.dist_eq]
      refine lt_of_le_of_lt (gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) y) ?_
      have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
      have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
      have h3 := (div_lt_iff₀ hδ).mp h2
      dsimp [ε, C0]; rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]; linarith
    have htend_tr : Tendsto (fun n => (gaussHessMat (gaussMollify l (ε n)) (lam • y)).trace) atTop
        (nhds (gaussHessMat l (lam • y)).trace) := by
      simp_rw [Matrix.trace, Matrix.diag_apply, gaussHessMat, Matrix.of_apply]
      refine tendsto_finsetSum Finset.univ fun i _ => ?_
      -- Dominated convergence for each diagonal entry `(e_i, e_i)`!
      unfold gaussHessBilin
      obtain ⟨hlm, Cl, kl, hCl, hlb⟩ := hl_poly
      let ei : EuclideanSpace ℝ (Fin d) := EuclideanSpace.single i 1
      let C0 := K * Real.sqrt d
      have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          (|l (lam • y + w)| + C0) * |inner ℝ ei w * inner ℝ ei w - inner ℝ ei ei|) (stdGauss d) := by
        refine Integrable.mono'
          ((integrable_pow_one_add_norm d (kl + 2)).const_mul ((Cl * (1 + ‖lam • y‖) ^ kl + C0) * (2 * ‖ei‖ * ‖ei‖)))
          (((continuous_abs.measurable.comp (hlm.comp (continuous_const.add continuous_id).measurable)).add measurable_const).mul
            (continuous_abs.measurable.comp
              (((innerSL ℝ ei).continuous.mul (innerSL ℝ ei).continuous).sub continuous_const).measurable)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => ?_)
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
        have htri : 1 + ‖lam • y + w‖ ≤ (1 + ‖lam • y‖) * (1 + ‖w‖) := by
          have := norm_add_le (lam • y) w; nlinarith [norm_nonneg (lam • y), norm_nonneg w]
        have h1 : |l (lam • y + w)| + C0 ≤ (Cl * (1 + ‖lam • y‖) ^ kl + C0) * (1 + ‖w‖) ^ kl := by
          have ha : |l (lam • y + w)| ≤ Cl * (1 + ‖lam • y‖) ^ kl * (1 + ‖w‖) ^ kl := by
            calc |l (lam • y + w)| ≤ Cl * (1 + ‖lam • y + w‖) ^ kl := hlb _
              _ ≤ Cl * ((1 + ‖lam • y‖) * (1 + ‖w‖)) ^ kl :=
                  mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri kl) hCl
              _ = Cl * (1 + ‖lam • y‖) ^ kl * (1 + ‖w‖) ^ kl := by rw [mul_pow]; ring
          have hge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kl := one_le_pow₀ (by linarith [norm_nonneg w])
          nlinarith [show 0 ≤ C0 by positivity]
        have h2 : |inner ℝ ei w * inner ℝ ei w - inner ℝ ei ei| ≤ (2 * ‖ei‖ * ‖ei‖) * (1 + ‖w‖) ^ 2 := by
          calc |inner ℝ ei w * inner ℝ ei w - inner ℝ ei ei|
              ≤ |inner ℝ ei w * inner ℝ ei w| + |inner ℝ ei ei| := abs_sub _ _
            _ ≤ (‖ei‖ * ‖w‖) * (‖ei‖ * ‖w‖) + ‖ei‖ * ‖ei‖ := by
                rw [abs_mul]; exact add_le_add (mul_le_mul (abs_real_inner_le_norm ei w)
                  (abs_real_inner_le_norm ei w) (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm ei ei)
            _ ≤ (2 * ‖ei‖ * ‖ei‖) * (1 + ‖w‖) ^ 2 := by
                have : 0 ≤ ‖ei‖ * ‖ei‖ := by positivity
                nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
        rw [pow_add]; linarith [mul_le_mul h1 h2 (abs_nonneg _) (by positivity)]
      refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
        (fun w => (|l (lam • y + w)| + C0) * |inner ℝ ei w * inner ℝ ei w - inner ℝ ei ei|)
        (fun n => (((hasPolyGrowth_of_lipschitz hK (gaussMollify_lipschitz hK hlip (hε_pos n) (hε_le1 n))).1.comp
          (continuous_const.add continuous_id).measurable).mul
          (((innerSL ℝ ei).continuous.mul (innerSL ℝ ei).continuous).sub continuous_const).measurable).aestronglyMeasurable)
        hdom
        (fun n => Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul]
          refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
          have h1 := gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) (lam • y + w)
          have h2 : |gaussMollify l (ε n) (lam • y + w)| ≤ |l (lam • y + w)| + ε n * C0 := by
            dsimp [C0]; linarith [abs_sub_abs_le_abs_sub (gaussMollify l (ε n) (lam • y + w)) (l (lam • y + w))]
          nlinarith [hε_le1 n, show 0 ≤ C0 by positivity])
        (Filter.Eventually.of_forall fun w => by
          have hlim : Tendsto (fun n => gaussMollify l (ε n) (lam • y + w)) atTop (nhds (l (lam • y + w))) := by
            rw [Metric.tendsto_atTop]; intro δ hδ
            obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
            refine ⟨N, fun n hn' => ?_⟩
            rw [Real.dist_eq]
            refine lt_of_le_of_lt (gaussMollify_unif_dist hK hlip (hε_pos n) (hε_le1 n) (lam • y + w)) ?_
            have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
            have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
            have h3 := (div_lt_iff₀ hδ).mp h2
            dsimp [ε, C0]; rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]; linarith
          exact hlim.mul_const _)
    exact le_of_tendsto_of_tendsto (htend_sm (lam • y))
      ((((htend_sm 0).const_mul (1 - lam)).add (htend_pt.const_mul lam)).add (htend_tr.const_mul lam))
      (Filter.Eventually.of_forall hstep_n)
  -- Step 3: Bound `tr(gaussHessMat l (lam • y)) ≤ 2 * tr(gaussHessMat l 0) + 8 * d * K * exp(-L^2 / 16)`!
  have htr_le : (gaussHessMat l (lam • y)).trace ≤
      2 * (gaussHessMat l 0).trace + 8 * (d : ℝ) * K * Real.exp (-L ^ 2 / 16) := by
    simp only [Matrix.trace, Matrix.diag_apply, gaussHessMat, Matrix.of_apply]
    have hly_bd : ‖lam • y‖ ≤ 10 / L ^ 2 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hlam0, hy_norm]; exact hx
    calc ∑ i : Fin d, gaussHessBilin l (lam • y) (EuclideanSpace.single i 1) (EuclideanSpace.single i 1)
        ≤ ∑ i : Fin d, (2 * gaussHessBilin l 0 (EuclideanSpace.single i 1) (EuclideanSpace.single i 1) +
            8 * K * Real.exp (-L ^ 2 / 16)) := Finset.sum_le_sum fun i _ =>
          gaussHessBilin_shift_le_two_mul hK hL hlip hconv hly_bd (by simp)
      _ = 2 * (∑ i : Fin d, gaussHessBilin l 0 (EuclideanSpace.single i 1) (EuclideanSpace.single i 1)) +
            8 * (d : ℝ) * K * Real.exp (-L ^ 2 / 16) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum]; simp; ring
  -- Combine Step 1, Step 2, Step 3 and divide by `lam > 0`!
  have hneg_g : inner ℝ (gaussGrad l 0) y = -inner ℝ (gaussGrad l 0) x := by
    dsimp [y]; rw [inner_neg_right]
  have hneg_H : gaussHessBilin l 0 y y = gaussHessBilin l 0 x x := by
    dsimp [y, gaussHessBilin]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    simp only [inner_neg_left, inner_neg_right, neg_neg]; ring
  rw [hneg_g, hneg_H] at htaylor
  have hcomb : lam * (gaussSmooth l 0 - l (-x) - 2 * (gaussHessMat l 0).trace +
      (lam / 4) * gaussHessBilin l 0 x x -
      (8 * (d : ℝ) + 2 * lam * ‖x‖ ^ 2) * K * Real.exp (-L ^ 2 / 16)) ≤
      lam * inner ℝ (gaussGrad l 0) x := by
    dsimp [y] at hupper
    have htr_mul := mul_le_mul_of_nonneg_left htr_le hlam0.le
    linarith
  exact le_of_mul_le_mul_left hcomb hlam0

end FocusInequality

end ML2BCO
