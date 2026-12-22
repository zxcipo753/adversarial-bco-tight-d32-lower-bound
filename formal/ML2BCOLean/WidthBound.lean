module

public import ML2BCOLean.FrameAnalysis
public import ML2BCOLean.HermiteChebyshev
public import ML2BCOLean.MatrixTools
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.MeasureTheory.Measure.Haar.OfBasis
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

@[expose] public section

open scoped BigOperators ENNReal NNReal ProbabilityTheory Matrix
open MeasureTheory ProbabilityTheory Set Filter

namespace ML2BCO

/-! ### Part 1: SVD Trace Formula -/
section TraceAndSVD

variable {d : ℕ}

/-- Trace in any orthonormal basis given by a linear isometry equivalence `E : ℝ^d ≃ₗᵢ[ℝ] ℝ^d`. -/
lemma trace_eq_sum_inner_isometry (A : Matrix (Fin d) (Fin d) ℝ)
    (E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)) :
    A.trace = ∑ j : Fin d, inner ℝ (E (EuclideanSpace.single j 1))
      (matApply A (E (EuclideanSpace.single j 1))) := by
  let P : Matrix (Fin d) (Fin d) ℝ := Matrix.of fun k j => (E (EuclideanSpace.single j 1)) k
  have hPTP : Pᵀ * P = 1 := by
    ext i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    simp only [Matrix.transpose_apply, P, Matrix.of_apply]
    have h1 : ∑ k : Fin d, (E (EuclideanSpace.single i 1)) k * (E (EuclideanSpace.single j 1)) k =
        inner ℝ (E (EuclideanSpace.single i 1)) (E (EuclideanSpace.single j 1)) := by
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      simp only [dotProduct, star_trivial]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    rw [h1, E.inner_map_map, EuclideanSpace.inner_single_left]
    simp
  have hPPT : P * Pᵀ = 1 := by
    have hdet : P.det ≠ 0 := by
      intro h0
      have h1 := congrArg Matrix.det hPTP
      rw [Matrix.det_mul, Matrix.det_transpose, h0, mul_zero, Matrix.det_one] at h1
      norm_num at h1
    have hinv : P⁻¹ = Pᵀ := by
      have h1 : Pᵀ = Pᵀ * (P * P⁻¹) := by rw [Matrix.mul_nonsing_inv P (isUnit_iff_ne_zero.mpr hdet), Matrix.mul_one]
      rw [← Matrix.mul_assoc, hPTP, Matrix.one_mul] at h1
      exact h1.symm
    rw [← hinv, Matrix.mul_nonsing_inv P (isUnit_iff_ne_zero.mpr hdet)]
  have htr : (Pᵀ * A * P).trace = A.trace := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc, hPPT, Matrix.mul_one]
  rw [← htr, Matrix.trace]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, P, Matrix.of_apply]
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [dotProduct, star_trivial, matApply_apply]
  have hrew : ∑ k : Fin d, (∑ l : Fin d, A k l * (E (EuclideanSpace.single j 1)) l) *
      (E (EuclideanSpace.single j 1)) k =
      ∑ l : Fin d, (∑ k : Fin d, (E (EuclideanSpace.single j 1)) k * A k l) *
        (E (EuclideanSpace.single j 1)) l := by
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun k _ => by ring
  exact hrew.symm

/-- SVD action formula on arbitrary vectors `x : ℝ^d`. -/
lemma matApply_of_svd {C : Matrix (Fin d) (Fin d) ℝ}
    {U E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)}
    {σ : Fin d → ℝ}
    (hsvd : ∀ i : Fin d, matApply C (E (EuclideanSpace.single i 1)) = σ i • U (EuclideanSpace.single i 1))
    (x : EuclideanSpace ℝ (Fin d)) :
    matApply C (E x) = U (WithLp.toLp 2 fun i => σ i * x i) := by
  have hx : x = ∑ i : Fin d, x i • EuclideanSpace.single i (1 : ℝ) := by
    ext k
    simp [Finset.sum_apply, Pi.single_apply]
  have hEx : E x = ∑ i : Fin d, x i • E (EuclideanSpace.single i (1 : ℝ)) := by
    conv_lhs => rw [hx]
    rw [map_sum]
    exact Finset.sum_congr rfl fun i _ => map_smul E (x i) _
  have hlin : ∀ (s : Finset (Fin d)) (f : Fin d → EuclideanSpace ℝ (Fin d)),
      matApply C (∑ i ∈ s, f i) = ∑ i ∈ s, matApply C (f i) := by
    intro s f
    classical
    induction s using Finset.induction_on with
    | empty => simp [matApply_zero_vec]
    | insert a s ha ih => rw [Finset.sum_insert ha, matApply_add, ih, Finset.sum_insert ha]
  have hsmul : ∀ (c : ℝ) (v : EuclideanSpace ℝ (Fin d)), matApply C (c • v) = c • matApply C v :=
    fun c v => matApply_smul C c v
  rw [hEx, hlin]
  have hsum : ∑ i : Fin d, matApply C (x i • E (EuclideanSpace.single i (1 : ℝ))) =
      ∑ i : Fin d, (σ i * x i) • U (EuclideanSpace.single i (1 : ℝ)) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hsmul, hsvd i, smul_smul, mul_comm]
  rw [hsum]
  have hrhs : WithLp.toLp 2 (fun i => σ i * x i) =
      ∑ i : Fin d, (σ i * x i) • EuclideanSpace.single i (1 : ℝ) := by
    ext k
    simp [Finset.sum_apply, Pi.single_apply]
  rw [hrhs, map_sum]
  exact Finset.sum_congr rfl fun i _ => (map_smul U (σ i * x i) _).symm

/-- SVD trace expansion of `(Cᵀ * M * C * Umat).trace` for symmetric `M, Umat`. -/
lemma trace_conj_mul_svd {C M Umat : Matrix (Fin d) (Fin d) ℝ}
    (hM : M.IsHermitian)
    {U E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)}
    {σ : Fin d → ℝ}
    (hsvd : ∀ i : Fin d, matApply C (E (EuclideanSpace.single i 1)) = σ i • U (EuclideanSpace.single i 1)) :
    (Cᵀ * M * C * Umat).trace =
      ∑ i : Fin d, ∑ j : Fin d,
        σ i * σ j *
          inner ℝ (U (EuclideanSpace.single i 1)) (matApply M (U (EuclideanSpace.single j 1))) *
          inner ℝ (E (EuclideanSpace.single i 1)) (matApply Umat (E (EuclideanSpace.single j 1))) := by
  rw [trace_eq_sum_inner_isometry (Cᵀ * M * C * Umat) E]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hstep1 : inner ℝ (E (EuclideanSpace.single j 1)) (matApply (Cᵀ * M * C * Umat) (E (EuclideanSpace.single j 1))) =
      inner ℝ (matApply C (E (EuclideanSpace.single j 1)))
        (matApply M (matApply C (matApply Umat (E (EuclideanSpace.single j 1))))) := by
    rw [matApply_mul, matApply_mul, matApply_mul, inner_matApply_transpose Cᵀ, Matrix.transpose_transpose]
  rw [hstep1, hsvd j]
  let y : EuclideanSpace ℝ (Fin d) := E.symm (matApply Umat (E (EuclideanSpace.single j 1)))
  have hy_eq : matApply Umat (E (EuclideanSpace.single j 1)) = E y := (E.apply_symm_apply _).symm
  have hy_coord : ∀ i : Fin d, y i = inner ℝ (E (EuclideanSpace.single i 1)) (matApply Umat (E (EuclideanSpace.single j 1))) := by
    intro i
    rw [show y i = inner ℝ (EuclideanSpace.single i 1) y by simp [EuclideanSpace.inner_single_left],
      ← E.inner_map_map, ← hy_eq]
  conv_lhs => rw [hy_eq, matApply_of_svd hsvd y]
  have hvec : WithLp.toLp 2 (fun i => σ i * y i) =
      ∑ i : Fin d, (σ i * y i) • EuclideanSpace.single i (1 : ℝ) := by
    ext k; simp [Finset.sum_apply, Pi.single_apply]
  rw [hvec, map_sum]
  have hM_sum : ∀ (s : Finset (Fin d)) (f : Fin d → EuclideanSpace ℝ (Fin d)),
      matApply M (∑ i ∈ s, f i) = ∑ i ∈ s, matApply M (f i) := by
    intro s f
    classical
    induction s using Finset.induction_on with
    | empty => simp [matApply_zero_vec]
    | insert a s ha ih => rw [Finset.sum_insert ha, matApply_add, ih, Finset.sum_insert ha]
  rw [hM_sum, inner_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul, matApply_smul, inner_smul_left, inner_smul_right, RCLike.conj_to_real,
    hy_coord i, inner_matApply_symm hM, real_inner_comm (matApply M (U (EuclideanSpace.single j 1)))]
  ring

end TraceAndSVD

/-! ### Part 2: Convex-Hull Formula for Mollified Support-Function Gradient -/
section MollifiedSuppGrad

variable {d : ℕ}

/-- Every affine hyperplane `{w | ⟨v, w⟩ = c}` (`v ≠ 0`) has `stdGauss d`-measure `0`. -/
lemma stdGauss_affine_hyperplane_zero {v : EuclideanSpace ℝ (Fin d)} (hv : v ≠ 0) (c : ℝ) :
    stdGauss d {w | inner ℝ v w = c} = 0 := by
  have hvn_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv
  let e : EuclideanSpace ℝ (Fin d) := ‖v‖⁻¹ • v
  have he : ‖e‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvn_pos), inv_mul_cancel₀ hvn_pos.ne']
  have hset : {w : EuclideanSpace ℝ (Fin d) | inner ℝ v w = c} =
      (fun w => inner ℝ e w) ⁻¹' {c / ‖v‖} := by
    ext w
    simp only [Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_singleton_iff, e, inner_smul_left,
      RCLike.conj_to_real]
    constructor
    · intro h; rw [h, div_eq_inv_mul]
    · intro h
      have h1 := congrArg (‖v‖ * ·) h
      rw [← mul_assoc, mul_inv_cancel₀ hvn_pos.ne', one_mul, mul_div_cancel₀ _ hvn_pos.ne'] at h1
      exact h1
  rw [hset]
  have hmeas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ e w) :=
    (innerSL ℝ e).continuous.measurable
  rw [← Measure.map_apply hmeas (measurableSet_singleton _), stdGauss_map_inner_unit he]
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, withDensity_apply _ (measurableSet_singleton _)]
  simp

/-- Helper: outside the tie hyperplanes, `suppFunc S` is locally equal to `x ↦ ⟨x, finsetArgmax S hS w⟩`. -/
private lemma suppFunc_locally_linear_of_unique (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) (w : EuclideanSpace ℝ (Fin d))
    (huniq : ∀ a ∈ S, a ≠ finsetArgmax S hS w → inner ℝ w a < inner ℝ w (finsetArgmax S hS w)) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ x : EuclideanSpace ℝ (Fin d), ‖x - w‖ < δ →
      suppFunc (S : Set (EuclideanSpace ℝ (Fin d))) x = inner ℝ x (finsetArgmax S hS w) := by
  let Y := finsetArgmax S hS
  let R : ℝ := S.sup' hS (fun y => ‖y‖)
  have hR : 0 ≤ R := le_trans (norm_nonneg _) (Finset.le_sup' (fun y => ‖y‖) hS.choose_spec)
  have hS_bd : ∀ y ∈ S, ‖y‖ ≤ R := fun y hy => Finset.le_sup' (fun y => ‖y‖) hy
  have hY_bd : ∀ z, ‖Y z‖ ≤ R := fun z => hS_bd (Y z) (finsetArgmax_mem S hS z)
  let S' := S.erase (Y w)
  by_cases hS' : S'.Nonempty
  · let γ := S'.inf' hS' (fun a => inner ℝ w (Y w) - inner ℝ w a)
    have hγ_pos : 0 < γ := by
      rw [Finset.lt_inf'_iff]; intro a ha
      have ⟨hne, haS⟩ := Finset.mem_erase.mp ha
      linarith [huniq a haS hne]
    refine ⟨γ / (2 * R + 1), by positivity, fun x hx => ?_⟩
    rw [suppFunc_finset_eq S hS x]
    refine le_antisymm ?_ (Finset.le_sup' (fun a => inner ℝ x a) (finsetArgmax_mem S hS w))
    rw [Finset.sup'_le_iff]; intro a ha
    by_cases haY : a = Y w
    · rw [haY]
    · have hγa : γ ≤ inner ℝ w (Y w) - inner ℝ w a :=
        Finset.inf'_le (fun a => inner ℝ w (Y w) - inner ℝ w a) (Finset.mem_erase.mpr ⟨haY, ha⟩)
      have hdiff : |inner ℝ (x - w) (a - Y w)| ≤ 2 * R * ‖x - w‖ := by
        calc |inner ℝ (x - w) (a - Y w)| ≤ ‖x - w‖ * ‖a - Y w‖ := abs_real_inner_le_norm _ _
          _ ≤ ‖x - w‖ * (‖a‖ + ‖Y w‖) := mul_le_mul_of_nonneg_left (norm_sub_le _ _) (norm_nonneg _)
          _ ≤ ‖x - w‖ * (R + R) := mul_le_mul_of_nonneg_left (add_le_add (hS_bd a ha) (hY_bd w)) (norm_nonneg _)
          _ = 2 * R * ‖x - w‖ := by ring
      have hlt : 2 * R * ‖x - w‖ < γ := by
        have h1 : ‖x - w‖ * (2 * R + 1) < γ := (lt_div_iff₀ (by positivity)).mp hx
        nlinarith [norm_nonneg (x - w)]
      have hexp : inner ℝ x a - inner ℝ x (Y w) =
          (inner ℝ w a - inner ℝ w (Y w)) + inner ℝ (x - w) (a - Y w) := by
        rw [inner_sub_left, inner_sub_right, inner_sub_right]; ring
      linarith [(abs_le.mp hdiff).2]
  · refine ⟨1, zero_lt_one, fun x _ => ?_⟩
    rw [suppFunc_finset_eq S hS x]
    refine le_antisymm ?_ (Finset.le_sup' (fun a => inner ℝ x a) (finsetArgmax_mem S hS w))
    rw [Finset.sup'_le_iff]; intro a ha
    by_cases haY : a = Y w
    · rw [haY]
    · exact absurd ⟨a, Finset.mem_erase.mpr ⟨haY, ha⟩⟩ hS'

/-- Mollified support-function gradient `gaussMollifyGrad (suppFunc S) ε v` lies in the convex
hull of `S`: it equals `∑ y ∈ S, p_y • y` with `p_y = P(Y(v + ε Z) = y)`. -/
theorem gaussMollifyGrad_suppFunc_eq_sum (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (v : EuclideanSpace ℝ (Fin d)) :
    (∀ y ∈ S, 0 ≤ (stdGauss d {z | finsetArgmax S hS (v + ε • z) = y}).toReal) ∧
    (∑ y ∈ S, (stdGauss d {z | finsetArgmax S hS (v + ε • z) = y}).toReal = 1) ∧
    gaussMollifyGrad (suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))) ε v =
      ∑ y ∈ S, (stdGauss d {z | finsetArgmax S hS (v + ε • z) = y}).toReal • y := by
  let h : EuclideanSpace ℝ (Fin d) → ℝ := suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))
  let Y : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := finsetArgmax S hS
  let R : ℝ := S.sup' hS (fun y => ‖y‖)
  have hR : 0 ≤ R := le_trans (norm_nonneg _) (Finset.le_sup' (fun y => ‖y‖) hS.choose_spec)
  have hS_bd : ∀ y ∈ S, ‖y‖ ≤ R := fun y hy => Finset.le_sup' (fun y => ‖y‖) hy
  have hY_meas : Measurable Y := measurable_finsetArgmax S hS
  have hh_lip : ∀ x y, |h x - h y| ≤ R * ‖x - y‖ :=
    fun x y => suppFunc_lipschitz (Finset.coe_nonempty.mpr hS) hS_bd x y
  have hh_poly : HasPolyGrowth h := hasPolyGrowth_of_lipschitz hR hh_lip
  let p : EuclideanSpace ℝ (Fin d) → ℝ := fun y =>
    (stdGauss d {z | Y (v + ε • z) = y}).toReal
  have hp_nn : ∀ y ∈ S, 0 ≤ p y := fun _ _ => ENNReal.toReal_nonneg
  have haff_meas : Measurable (fun z : EuclideanSpace ℝ (Fin d) => v + ε • z) :=
    (by fun_prop : Continuous fun z : EuclideanSpace ℝ (Fin d) => v + ε • z).measurable
  have hmeas_set : ∀ y : EuclideanSpace ℝ (Fin d),
      MeasurableSet {z : EuclideanSpace ℝ (Fin d) | Y (v + ε • z) = y} := fun y =>
    (hY_meas.comp haff_meas) (measurableSet_singleton y)
  have hp_sum : ∑ y ∈ S, p y = 1 := by
    have huniv : (⋃ y ∈ S, {z : EuclideanSpace ℝ (Fin d) | Y (v + ε • z) = y}) = Set.univ := by
      ext z; simp only [Set.mem_iUnion, Set.mem_ofPred_eq, Set.mem_univ, iff_true]
      exact ⟨Y (v + ε • z), finsetArgmax_mem S hS _, rfl⟩
    have hdisj : Set.PairwiseDisjoint (S : Set (EuclideanSpace ℝ (Fin d)))
        (fun y => {z : EuclideanSpace ℝ (Fin d) | Y (v + ε • z) = y}) := by
      intro a _ b _ hab
      rw [Function.onFun, Set.disjoint_left]
      intro z ha hb
      exact hab (ha.symm.trans hb)
    have hm_sum : ∑ y ∈ S, stdGauss d {z | Y (v + ε • z) = y} = 1 := by
      rw [← measure_biUnion_finset hdisj (fun y _ => hmeas_set y), huniv, measure_univ]
    have htoReal : ∑ y ∈ S, (stdGauss d {z | Y (v + ε • z) = y}).toReal =
        (∑ y ∈ S, stdGauss d {z | Y (v + ε • z) = y}).toReal :=
      (ENNReal.toReal_sum fun y _ => measure_ne_top _ _).symm
    dsimp [p]; rw [htoReal, hm_sum, ENNReal.toReal_one]
  have hinner_eq : ∀ u : EuclideanSpace ℝ (Fin d),
      inner ℝ (gaussMollifyGrad h ε v) u = inner ℝ (∑ y ∈ S, p y • y) u := by
    intro u
    have hsp := hasPolyGrowth_comp_smul hh_poly (by rw [abs_of_pos hε0]; exact hε1)
    have hder : HasDerivAt (fun t : ℝ => gaussMollify h ε (v + t • u))
        (inner ℝ (gaussMollifyGrad h ε v) u) 0 := by
      have hline := hasDerivAt_gaussSmooth_line hsp (ε⁻¹ • v) u 0
      have hlin : HasDerivAt (fun t : ℝ => ε⁻¹ * t) ε⁻¹ (0 : ℝ) := by
        simpa using (hasDerivAt_id (0 : ℝ)).const_mul ε⁻¹
      have hc := (by simpa using hline : HasDerivAt (fun s => gaussSmooth (fun y => h (ε • y))
          (ε⁻¹ • v + s • u)) _ (ε⁻¹ * (0 : ℝ))).comp (0 : ℝ) hlin
      have hfun : (fun s => gaussSmooth (fun y => h (ε • y)) (ε⁻¹ • v + s • u)) ∘
          (fun t : ℝ => ε⁻¹ * t) = fun t : ℝ => gaussMollify h ε (v + t • u) := by
        funext t
        simp only [Function.comp_def, gaussMollify_eq_gaussSmooth h hε0.ne']
        congr 1; rw [smul_add, smul_smul]
      rw [hfun] at hc
      refine hc.congr_deriv ?_
      rw [gaussMollifyGrad_eq_gaussGrad h hε0.ne' v, inner_smul_left, RCLike.conj_to_real]
      simp [mul_comm]
    let tn : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
    have htn_pos : ∀ n, 0 < tn n := fun n => by dsimp [tn]; positivity
    have hLHS : Tendsto (fun n => (gaussMollify h ε (v + tn n • u) - gaussMollify h ε v) / tn n)
        atTop (nhds (inner ℝ (gaussMollifyGrad h ε v) u)) := by
      have hseq : Tendsto tn atTop (nhdsWithin 0 (Set.Ioi 0)) :=
        tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
          (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds))
          (Filter.Eventually.of_forall fun n => by simp [Set.mem_Ioi, htn_pos n])
      exact (hder.tendsto_slope_zero_right.comp hseq).congr fun n => by simp [div_eq_inv_mul]
    have hint_shift : ∀ a : EuclideanSpace ℝ (Fin d), Integrable (fun z => h (a + ε • z)) (stdGauss d) := fun a => by
      refine (integrable_hasPolyGrowth_shift hsp (ε⁻¹ • a)).congr (Filter.Eventually.of_forall fun z => ?_)
      dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ hε0.ne', one_smul]
    have hrew_n : ∀ n : ℕ,
        (gaussMollify h ε (v + tn n • u) - gaussMollify h ε v) / tn n =
          ∫ z, (h (v + tn n • u + ε • z) - h (v + ε • z)) / tn n ∂stdGauss d := fun n => by
      dsimp [gaussMollify]
      rw [← integral_sub (hint_shift (v + tn n • u)) (hint_shift v), ← integral_div]
    have hae_unique : ∀ᵐ z ∂stdGauss d, ∀ a ∈ S, a ≠ Y (v + ε • z) →
        inner ℝ (v + ε • z) a < inner ℝ (v + ε • z) (Y (v + ε • z)) := by
      let T : Set (EuclideanSpace ℝ (Fin d)) :=
        ⋃ (a ∈ S) (b ∈ S) (_ : a ≠ b), {z | inner ℝ (a - b) z = -(inner ℝ v (a - b) / ε)}
      have hT0 : stdGauss d T = 0 := by
        refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun a _ => ?_
        refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun b _ => ?_
        refine measure_iUnion_null fun hab => stdGauss_affine_hyperplane_zero (sub_ne_zero.mpr hab) _
      have hae : ∀ᵐ z ∂stdGauss d, z ∉ T := by rw [ae_iff]; simpa using hT0
      filter_upwards [hae] with z hz a ha hne
      have hle : inner ℝ (v + ε • z) a ≤ inner ℝ (v + ε • z) (Y (v + ε • z)) := by
        rw [inner_finsetArgmax_eq_suppFunc S hS _, suppFunc_finset_eq S hS _]
        exact Finset.le_sup' (fun x => inner ℝ (v + ε • z) x) ha
      refine lt_of_le_of_ne hle fun heq => hz ?_
      refine Set.mem_biUnion ha (Set.mem_biUnion (finsetArgmax_mem S hS (v + ε • z)) ?_)
      refine Set.mem_iUnion.mpr ⟨hne, ?_⟩
      simp only [Set.mem_ofPred_eq]
      have h0 : inner ℝ (v + ε • z) (a - Y (v + ε • z)) = 0 := by
        rw [inner_sub_right]; dsimp [Y] at heq; linarith
      rw [inner_add_left, inner_smul_left, RCLike.conj_to_real, real_inner_comm (a - Y (v + ε • z)) z] at h0
      have h1 : ε * inner ℝ (a - Y (v + ε • z)) z = -inner ℝ v (a - Y (v + ε • z)) := by linarith
      have h2 := congrArg (· / ε) h1
      rw [mul_div_cancel_left₀ _ hε0.ne', neg_div] at h2
      exact h2
    have hpt_lim : ∀ᵐ z ∂stdGauss d,
        Tendsto (fun n => (h (v + tn n • u + ε • z) - h (v + ε • z)) / tn n)
          atTop (nhds (inner ℝ (Y (v + ε • z)) u)) := by
      filter_upwards [hae_unique] with z huniq
      obtain ⟨δ, hδ_pos, hloc⟩ := suppFunc_locally_linear_of_unique S hS (v + ε • z) huniq
      refine tendsto_const_nhds.congr' ?_
      obtain ⟨N, hN⟩ := exists_nat_gt (‖u‖ / δ)
      filter_upwards [eventually_ge_atTop N] with n hn
      have hnorm : ‖(v + tn n • u + ε • z) - (v + ε • z)‖ < δ := by
        have hsub : (v + tn n • u + ε • z) - (v + ε • z) = tn n • u := by abel
        rw [hsub, norm_smul, Real.norm_eq_abs, abs_of_pos (htn_pos n)]
        have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
        have h2 : ‖u‖ / δ < (n : ℝ) + 1 := by linarith
        have h3 := (div_lt_iff₀ hδ_pos).mp h2
        dsimp [tn]; rw [inv_mul_lt_iff₀ (by positivity)]; linarith
      rw [show h (v + tn n • u + ε • z) = inner ℝ (v + tn n • u + ε • z) (Y (v + ε • z)) from hloc _ hnorm,
        show h (v + ε • z) = inner ℝ (v + ε • z) (Y (v + ε • z)) from hloc (v + ε • z) (by simp [hδ_pos])]
      have hadd : v + tn n • u + ε • z = (v + ε • z) + tn n • u := by abel
      rw [hadd, inner_add_left, inner_smul_left, RCLike.conj_to_real, add_sub_cancel_left,
        mul_div_cancel_left₀ _ (htn_pos n).ne', real_inner_comm]
    have hmeas_q : ∀ n : ℕ, AEStronglyMeasurable (fun z : EuclideanSpace ℝ (Fin d) =>
        (h (v + tn n • u + ε • z) - h (v + ε • z)) / tn n) (stdGauss d) := fun n => by
      have hm1 : Measurable (fun z : EuclideanSpace ℝ (Fin d) => v + tn n • u + ε • z) :=
        (by fun_prop : Continuous fun z : EuclideanSpace ℝ (Fin d) => v + tn n • u + ε • z).measurable
      exact (((hh_poly.1.comp hm1).sub (hh_poly.1.comp haff_meas)).div_const (tn n)).aestronglyMeasurable
    have hRHS : Tendsto (fun n => ∫ z, (h (v + tn n • u + ε • z) - h (v + ε • z)) / tn n ∂stdGauss d)
        atTop (nhds (∫ z, inner ℝ (Y (v + ε • z)) u ∂stdGauss d)) :=
      MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
        (fun _ => R * ‖u‖) hmeas_q (integrable_const _)
        (fun n => Filter.Eventually.of_forall fun z => by
          rw [Real.norm_eq_abs, abs_div, abs_of_pos (htn_pos n), div_le_iff₀ (htn_pos n)]
          have h1 := hh_lip (v + tn n • u + ε • z) (v + ε • z)
          have hsub : (v + tn n • u + ε • z) - (v + ε • z) = tn n • u := by abel
          rw [hsub, norm_smul, Real.norm_eq_abs, abs_of_pos (htn_pos n)] at h1
          linarith)
        hpt_lim
    have heq_int : inner ℝ (gaussMollifyGrad h ε v) u = ∫ z, inner ℝ (Y (v + ε • z)) u ∂stdGauss d := by
      simp_rw [hrew_n] at hLHS
      exact tendsto_nhds_unique hLHS hRHS
    have hsum_eval : ∫ z, inner ℝ (Y (v + ε • z)) u ∂stdGauss d = inner ℝ (∑ y ∈ S, p y • y) u := by
      have hdecomp : (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ (Y (v + ε • z)) u) =
          fun z => ∑ y ∈ S, {w | Y (v + ε • w) = y}.indicator (fun _ => inner ℝ y u) z := by
        funext z
        rw [Finset.sum_eq_single (Y (v + ε • z))]
        · simp [Set.indicator]
        · intro y _ hy; simp [Set.indicator, Ne.symm hy]
        · intro hmem; exact absurd (finsetArgmax_mem S hS _) hmem
      rw [hdecomp, integral_finsetSum S (fun y _ => (integrable_const _).indicator (hmeas_set y)),
        sum_inner]
      refine Finset.sum_congr rfl fun y _ => ?_
      rw [integral_indicator_const _ (hmeas_set y), smul_eq_mul, inner_smul_left, RCLike.conj_to_real]
      rfl
    exact heq_int.trans hsum_eval
  refine ⟨hp_nn, hp_sum, ?_⟩
  ext i
  have hi := hinner_eq (EuclideanSpace.single i 1)
  simpa [EuclideanSpace.inner_single_right] using hi

/-- Upper bound for `gaussMollify l ε (a + C ∇ h_ε(v))` when `l (a + C y) ≤ B_val` for all `y ∈ S`. -/
theorem gaussMollify_suppFunc_upper {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {Kl B_val : ℝ} (hKl : 0 ≤ Kl)
    (hl_lip : ∀ x y, |l x - l y| ≤ Kl * ‖x - y‖)
    (hl_conv : ConvexOn ℝ Set.univ l)
    (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (C : Matrix (Fin d) (Fin d) ℝ) (a : EuclideanSpace ℝ (Fin d))
    (hB : ∀ y ∈ S, l (a + matApply C y) ≤ B_val)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (v : EuclideanSpace ℝ (Fin d)) :
    gaussMollify l ε (a + matApply C (gaussMollifyGrad (suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))) ε v)) ≤
      B_val + ε * Kl * Real.sqrt d := by
  let p : EuclideanSpace ℝ (Fin d) → ℝ := fun y =>
    (stdGauss d {z | finsetArgmax S hS (v + ε • z) = y}).toReal
  obtain ⟨hp_nn, hp_sum, hgrad⟩ := gaussMollifyGrad_suppFunc_eq_sum S hS hε0 hε1 v
  have hl_poly := hasPolyGrowth_of_lipschitz hKl hl_lip
  have hconv_ε := gaussMollify_convexOn hl_poly hl_conv hε0 hε1
  have hlin : ∀ (s : Finset (EuclideanSpace ℝ (Fin d)))
      (f : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)),
      matApply C (∑ y ∈ s, f y) = ∑ y ∈ s, matApply C (f y) := by
    intro s f
    classical
    induction s using Finset.induction_on with
    | empty => simp [matApply_zero_vec]
    | insert x s hx ih => rw [Finset.sum_insert hx, matApply_add, ih, Finset.sum_insert hx]
  have hpt_eq : a + matApply C (∑ y ∈ S, p y • y) = ∑ y ∈ S, p y • (a + matApply C y) := by
    rw [hlin]
    have ha : a = ∑ y ∈ S, p y • a := by rw [← Finset.sum_smul, hp_sum, one_smul]
    conv_lhs => rw [ha]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [matApply_smul, smul_add]
  rw [hgrad, hpt_eq]
  calc gaussMollify l ε (∑ y ∈ S, p y • (a + matApply C y))
      ≤ ∑ y ∈ S, p y * gaussMollify l ε (a + matApply C y) := by
        simpa only [smul_eq_mul] using
          hconv_ε.map_sum_le (p := fun y => a + matApply C y) hp_nn hp_sum (fun _ _ => Set.mem_univ _)
    _ ≤ ∑ y ∈ S, p y * (B_val + ε * Kl * Real.sqrt d) := Finset.sum_le_sum fun y hy => by
        refine mul_le_mul_of_nonneg_left ?_ (hp_nn y hy)
        have hd := gaussMollify_unif_dist hKl hl_lip hε0 hε1 (a + matApply C y)
        linarith [(abs_le.mp hd).2, hB y hy]
    _ = B_val + ε * Kl * Real.sqrt d := by rw [← Finset.sum_mul, hp_sum, one_mul]

/-- Supporting hyperplane inequality for `gaussMollify l ε`:
`⟨∇ l_ε(w), x - w⟩ ≤ l_ε(x) - l_ε(w)` for convex `Kl`-Lipschitz `l`. -/
lemma gaussMollifyGrad_convex_ineq {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {Kl : ℝ} (hKl : 0 ≤ Kl)
    (hl_lip : ∀ x y, |l x - l y| ≤ Kl * ‖x - y‖)
    (hl_conv : ConvexOn ℝ Set.univ l)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (w x : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (gaussMollifyGrad l ε w) (x - w) ≤ gaussMollify l ε x - gaussMollify l ε w := by
  have hl_poly := hasPolyGrowth_of_lipschitz hKl hl_lip
  have hconv_ε := gaussMollify_convexOn hl_poly hl_conv hε0 hε1
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hder : HasDerivAt (fun t : ℝ => gaussMollify l ε (w + t • (x - w)))
      (inner ℝ (gaussMollifyGrad l ε w) (x - w)) 0 := by
    have hline := hasDerivAt_gaussSmooth_line hsp (ε⁻¹ • w) (x - w) 0
    have hlin : HasDerivAt (fun t : ℝ => ε⁻¹ * t) ε⁻¹ (0 : ℝ) := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul ε⁻¹
    have hc := (by simpa using hline : HasDerivAt (fun s => gaussSmooth (fun y => l (ε • y))
        (ε⁻¹ • w + s • (x - w))) _ (ε⁻¹ * (0 : ℝ))).comp (0 : ℝ) hlin
    have hfun : (fun s => gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • w + s • (x - w))) ∘
        (fun t : ℝ => ε⁻¹ * t) = fun t : ℝ => gaussMollify l ε (w + t • (x - w)) := by
      funext t
      simp only [Function.comp_def, gaussMollify_eq_gaussSmooth l hε0.ne']
      congr 1; rw [smul_add, smul_smul]
    rw [hfun] at hc
    refine hc.congr_deriv ?_
    rw [gaussMollifyGrad_eq_gaussGrad l hε0.ne' w, inner_smul_left, RCLike.conj_to_real]
    simp [mul_comm]
  have hsec : ∀ t : ℝ, 0 < t → t ≤ 1 →
      (gaussMollify l ε (w + t • (x - w)) - gaussMollify l ε w) / t ≤
        gaussMollify l ε x - gaussMollify l ε w := fun t ht0 ht1 => by
    have hcomb : w + t • (x - w) = (1 - t) • w + t • x := by
      rw [smul_sub, sub_smul, one_smul]; abel
    have hc := hconv_ε.2 (Set.mem_univ w) (Set.mem_univ x) (by linarith : (0 : ℝ) ≤ 1 - t) ht0.le (by ring)
    simp only [smul_eq_mul] at hc
    rw [hcomb, div_le_iff₀ ht0]; linarith
  have htend : Tendsto (fun m : ℕ => (gaussMollify l ε (w + ((m : ℝ) + 1)⁻¹ • (x - w)) - gaussMollify l ε w) /
      ((m : ℝ) + 1)⁻¹) atTop (nhds (inner ℝ (gaussMollifyGrad l ε w) (x - w))) := by
    have hseq : Tendsto (fun m : ℕ => ((m : ℝ) + 1)⁻¹) atTop (nhdsWithin 0 (Set.Ioi 0)) :=
      tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
        (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds))
        (Filter.Eventually.of_forall fun m => by simp [Set.mem_Ioi]; positivity)
    exact (hder.tendsto_slope_zero_right.comp hseq).congr fun m => by simp [mul_comm]
  exact le_of_tendsto htend (Filter.Eventually.of_forall fun m =>
    hsec ((m : ℝ) + 1)⁻¹ (by positivity) (by rw [inv_le_one₀ (by positivity)]; linarith))

end MollifiedSuppGrad

/-! ### Part 3: Bivariate Gaussian Density & Slepian IBP Monotonicity -/
section BivariateGaussianIBP

/-- 1D Fundamental Theorem of Calculus on `ℝ`: if `F'` is continuous and integrable and `F → 0`
at `±∞`, then `∫ x, F' x = 0`. -/
lemma integral_deriv_eq_zero_of_tendsto_zero {F F' : ℝ → ℝ}
    (hder : ∀ x, HasDerivAt F (F' x) x) (hcont : Continuous F')
    (hint : Integrable F' volume)
    (htop : Tendsto F atTop (nhds 0)) (hbot : Tendsto F atBot (nhds 0)) :
    ∫ x, F' x ∂volume = 0 := by
  have htend_int : Tendsto (fun n : ℕ => ∫ x in (-(n : ℝ))..(n : ℝ), F' x) atTop
      (nhds (∫ x, F' x ∂volume)) :=
    MeasureTheory.intervalIntegral_tendsto_integral hint
      (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)
      tendsto_natCast_atTop_atTop
  have heval : ∀ n : ℕ, ∫ x in (-(n : ℝ))..(n : ℝ), F' x = F (n : ℝ) - F (-(n : ℝ)) := fun n =>
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hder x)
      (hcont.intervalIntegrable _ _)
  have htend_sub : Tendsto (fun n : ℕ => F (n : ℝ) - F (-(n : ℝ))) atTop (nhds 0) := by
    have h1 := htop.comp tendsto_natCast_atTop_atTop
    have h2 := hbot.comp (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)
    simpa using h1.sub h2
  simp_rw [heval] at htend_int
  exact tendsto_nhds_unique htend_int htend_sub

/-- 1D Integration by Parts on `ℝ` for `C¹` functions whose product vanishes at `±∞`. -/
lemma integral_mul_deriv_ibp {f f' g g' : ℝ → ℝ}
    (hf : ∀ x, HasDerivAt f (f' x) x) (hg : ∀ x, HasDerivAt g (g' x) x)
    (hf'_cont : Continuous f') (hg'_cont : Continuous g')
    (hint1 : Integrable (fun x => f' x * g x) volume)
    (hint2 : Integrable (fun x => f x * g' x) volume)
    (htop : Tendsto (fun x => f x * g x) atTop (nhds 0))
    (hbot : Tendsto (fun x => f x * g x) atBot (nhds 0)) :
    ∫ x, f' x * g x ∂volume = -(∫ x, f x * g' x ∂volume) := by
  have hf_cont : Continuous f := continuous_iff_continuousAt.mpr fun x => (hf x).continuousAt
  have hg_cont : Continuous g := continuous_iff_continuousAt.mpr fun x => (hg x).continuousAt
  have h0 := integral_deriv_eq_zero_of_tendsto_zero
    (F := fun x => f x * g x) (F' := fun x => f' x * g x + f x * g' x)
    (fun x => (hf x).mul (hg x))
    ((hf'_cont.mul hg_cont).add (hf_cont.mul hg'_cont))
    (hint1.add hint2) htop hbot
  rw [integral_add hint1 hint2] at h0
  linarith

/-- Bivariate standard normal density with correlation `ρ` (`|ρ| < 1`). -/
noncomputable def bivGaussDensity (ρ x y : ℝ) : ℝ :=
  (2 * Real.pi * Real.sqrt (1 - ρ ^ 2))⁻¹ *
    Real.exp (-(x ^ 2 - 2 * ρ * x * y + y ^ 2) / (2 * (1 - ρ ^ 2)))

/-- `y`-derivative of `bivGaussDensity ρ x y`. -/
noncomputable def bivGaussDensityDerivY (ρ x y : ℝ) : ℝ :=
  -((y - ρ * x) / (1 - ρ ^ 2)) * bivGaussDensity ρ x y

/-- `ρ`-derivative (equivalently `∂_x ∂_y`) of `bivGaussDensity ρ x y`. -/
noncomputable def bivGaussDensityDerivRho (ρ x y : ℝ) : ℝ :=
  (ρ / (1 - ρ ^ 2) + (x - ρ * y) * (y - ρ * x) / (1 - ρ ^ 2) ^ 2) * bivGaussDensity ρ x y

lemma bivGaussDensity_nonneg (ρ x y : ℝ) : 0 ≤ bivGaussDensity ρ x y := by
  unfold bivGaussDensity
  exact mul_nonneg (inv_nonneg.mpr (by positivity)) (Real.exp_pos _).le

lemma bivGaussDensity_hasDerivAt_y {ρ : ℝ} (hρ : |ρ| < 1) (x y : ℝ) :
    HasDerivAt (fun t => bivGaussDensity ρ x t) (bivGaussDensityDerivY ρ x y) y := by
  have hs_pos : 0 < 1 - ρ ^ 2 := by
    have : ρ ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg ρ]
    linarith
  have hq : HasDerivAt (fun t => -(x ^ 2 - 2 * ρ * x * t + t ^ 2) / (2 * (1 - ρ ^ 2)))
      (-((y - ρ * x) / (1 - ρ ^ 2))) y := by
    have h1 : HasDerivAt (fun t : ℝ => x ^ 2 - 2 * ρ * x * t + t ^ 2) (-(2 * ρ * x) + 2 * y) y := by
      have ha : HasDerivAt (fun t : ℝ => x ^ 2 - 2 * ρ * x * t) (0 - 2 * ρ * x * 1) y :=
        (hasDerivAt_const y (x ^ 2)).sub ((hasDerivAt_id y).const_mul (2 * ρ * x))
      have hb := ha.add (hasDerivAt_pow 2 y)
      exact hb.congr_deriv (by norm_num)
    have h2 := (h1.neg).div_const (2 * (1 - ρ ^ 2))
    refine h2.congr_deriv ?_
    field_simp [hs_pos.ne']; ring
  have h := (hq.exp).const_mul (2 * Real.pi * Real.sqrt (1 - ρ ^ 2))⁻¹
  refine h.congr_deriv ?_
  unfold bivGaussDensityDerivY bivGaussDensity; ring

lemma bivGaussDensityDerivY_hasDerivAt_x {ρ : ℝ} (hρ : |ρ| < 1) (x y : ℝ) :
    HasDerivAt (fun t => bivGaussDensityDerivY ρ t y) (bivGaussDensityDerivRho ρ x y) x := by
  have hs_pos : 0 < 1 - ρ ^ 2 := by
    have : ρ ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg ρ]
    linarith
  have hg_x : HasDerivAt (fun t => bivGaussDensity ρ t y)
      (-((x - ρ * y) / (1 - ρ ^ 2)) * bivGaussDensity ρ x y) x := by
    have hq : HasDerivAt (fun t => -(t ^ 2 - 2 * ρ * t * y + y ^ 2) / (2 * (1 - ρ ^ 2)))
        (-((x - ρ * y) / (1 - ρ ^ 2))) x := by
      have h1 : HasDerivAt (fun t : ℝ => t ^ 2 - 2 * ρ * t * y + y ^ 2) (2 * x - 2 * ρ * y) x := by
        have ha : HasDerivAt (fun t : ℝ => 2 * ρ * t * y) (2 * ρ * y) x := by
          have := ((hasDerivAt_id x).const_mul (2 * ρ)).mul_const y
          simpa using this
        have hb : HasDerivAt (fun t : ℝ => t ^ 2 - 2 * ρ * t * y + y ^ 2) ((2 : ℕ) * x ^ (2 - 1) - 2 * ρ * y) x :=
          ((hasDerivAt_pow 2 x).sub ha).add_const (y ^ 2)
        exact hb.congr_deriv (by norm_num)
      have h2 := (h1.neg).div_const (2 * (1 - ρ ^ 2))
      refine h2.congr_deriv ?_
      field_simp [hs_pos.ne']
    have h := (hq.exp).const_mul (2 * Real.pi * Real.sqrt (1 - ρ ^ 2))⁻¹
    refine h.congr_deriv ?_
    unfold bivGaussDensity; ring
  have hlin : HasDerivAt (fun t : ℝ => -((y - ρ * t) / (1 - ρ ^ 2))) (ρ / (1 - ρ ^ 2)) x := by
    have h0 : HasDerivAt (fun t : ℝ => (y - ρ * t) / (1 - ρ ^ 2)) ((0 - ρ * 1) / (1 - ρ ^ 2)) x :=
      ((hasDerivAt_const x y).sub ((hasDerivAt_id x).const_mul ρ)).div_const (1 - ρ ^ 2)
    refine h0.neg.congr_deriv ?_
    field_simp [hs_pos.ne']; ring
  have hmul := hlin.mul hg_x
  refine hmul.congr_deriv ?_
  unfold bivGaussDensityDerivRho
  field_simp [hs_pos.ne']

/-- Fundamental Slepian / Mehler PDE identity: `∂_ρ bivGaussDensity ρ x y = bivGaussDensityDerivRho ρ x y`. -/
lemma bivGaussDensity_hasDerivAt_rho {ρ : ℝ} (hρ : |ρ| < 1) (x y : ℝ) :
    HasDerivAt (fun r => bivGaussDensity r x y) (bivGaussDensityDerivRho ρ x y) ρ := by
  have hs_pos : 0 < 1 - ρ ^ 2 := by
    have : ρ ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg ρ]
    linarith
  have hsqrt_pos : 0 < Real.sqrt (1 - ρ ^ 2) := Real.sqrt_pos.mpr hs_pos
  have hs_der : HasDerivAt (fun r : ℝ => 1 - r ^ 2) (-2 * ρ) ρ := by
    have h := (hasDerivAt_const ρ (1 : ℝ)).sub (hasDerivAt_pow 2 ρ)
    refine h.congr_deriv ?_; norm_num
  have hpref : HasDerivAt (fun r : ℝ => (2 * Real.pi * Real.sqrt (1 - r ^ 2))⁻¹)
      ((ρ / (1 - ρ ^ 2)) * (2 * Real.pi * Real.sqrt (1 - ρ ^ 2))⁻¹) ρ := by
    have h1 := (hs_der.sqrt hs_pos.ne').const_mul (2 * Real.pi)
    have h2 := h1.inv (by positivity : 2 * Real.pi * Real.sqrt (1 - ρ ^ 2) ≠ 0)
    refine h2.congr_deriv ?_
    field_simp [hs_pos.ne', hsqrt_pos.ne', Real.pi_ne_zero]
    rw [Real.sq_sqrt hs_pos.le]
  have hnum : HasDerivAt (fun r : ℝ => -(x ^ 2 - 2 * r * x * y + y ^ 2)) (2 * x * y) ρ := by
    have h1 : HasDerivAt (fun r : ℝ => 2 * r * x * y) (2 * x * y) ρ := by
      have := (((hasDerivAt_id ρ).const_mul 2).mul_const x).mul_const y
      simpa using this
    have h2 := ((hasDerivAt_const ρ (x ^ 2)).sub h1).add_const (y ^ 2)
    refine h2.neg.congr_deriv ?_; ring
  have hden : HasDerivAt (fun r : ℝ => 2 * (1 - r ^ 2)) (-4 * ρ) ρ := by
    have := hs_der.const_mul 2
    refine this.congr_deriv ?_; ring
  have hexp_arg : HasDerivAt (fun r : ℝ => -(x ^ 2 - 2 * r * x * y + y ^ 2) / (2 * (1 - r ^ 2)))
      ((x - ρ * y) * (y - ρ * x) / (1 - ρ ^ 2) ^ 2) ρ := by
    have h := hnum.div hden (by positivity : 2 * (1 - ρ ^ 2) ≠ 0)
    refine h.congr_deriv ?_
    field_simp [hs_pos.ne']; ring
  have hprod := hpref.mul hexp_arg.exp
  refine hprod.congr_deriv ?_
  unfold bivGaussDensityDerivRho bivGaussDensity
  field_simp [hs_pos.ne']

/-- Uniform Gaussian envelope for `bivGaussDensity` and its derivatives on `|ρ| ≤ 3/4`. -/
lemma bivGaussDensity_envelope {ρ : ℝ} (hρ : |ρ| ≤ 3 / 4) (x y : ℝ) :
    bivGaussDensity ρ x y ≤ Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8) ∧
    |bivGaussDensityDerivY ρ x y| ≤ 4 * (1 + |x|) * (1 + |y|) * (Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8)) ∧
    |bivGaussDensityDerivRho ρ x y| ≤ 32 * (1 + x ^ 2) * (1 + y ^ 2) * (Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8)) := by
  have hs_ge : (7 : ℝ) / 16 ≤ 1 - ρ ^ 2 := by
    have h1 : ρ ^ 2 ≤ (3 / 4 : ℝ) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hρ 2
    linarith
  have hs_le : 1 - ρ ^ 2 ≤ 1 := by linarith [sq_nonneg ρ]
  have hs_pos : 0 < 1 - ρ ^ 2 := by linarith
  have hexp_le : Real.exp (-(x ^ 2 - 2 * ρ * x * y + y ^ 2) / (2 * (1 - ρ ^ 2))) ≤
      Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8) := by
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have h2xy : 2 * ρ * x * y ≤ (3 / 4 : ℝ) * (x ^ 2 + y ^ 2) := by
      have h1 : 2 * |x * y| ≤ x ^ 2 + y ^ 2 := by
        rw [abs_mul]; nlinarith [sq_nonneg (|x| - |y|), sq_abs x, sq_abs y]
      have h2 : 2 * ρ * x * y ≤ |ρ| * (2 * |x * y|) := by
        have hle := le_abs_self (2 * ρ * x * y)
        have heq : |2 * ρ * x * y| = |ρ| * (2 * |x * y|) := by
          rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_mul]; ring
        linarith
      nlinarith [abs_nonneg (x * y)]
    have hnum : (1 / 4 : ℝ) * (x ^ 2 + y ^ 2) ≤ x ^ 2 - 2 * ρ * x * y + y ^ 2 := by linarith
    have hquot : (x ^ 2 + y ^ 2) / 8 ≤ (x ^ 2 - 2 * ρ * x * y + y ^ 2) / (2 * (1 - ρ ^ 2)) := by
      rw [div_le_div_iff₀ (by norm_num) (by positivity)]
      nlinarith
    have hrew : -x ^ 2 / 8 + -y ^ 2 / 8 = -((x ^ 2 + y ^ 2) / 8) := by ring
    have hrew2 : -(x ^ 2 - 2 * ρ * x * y + y ^ 2) / (2 * (1 - ρ ^ 2)) =
        -((x ^ 2 - 2 * ρ * x * y + y ^ 2) / (2 * (1 - ρ ^ 2))) := by ring
    linarith
  have hpref_le : (2 * Real.pi * Real.sqrt (1 - ρ ^ 2))⁻¹ ≤ 1 := by
    rw [inv_le_one₀ (by positivity)]
    have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
    have hsq : (1 / 2 : ℝ) ≤ Real.sqrt (1 - ρ ^ 2) := by
      have h1 : (1 / 2 : ℝ) ^ 2 ≤ 1 - ρ ^ 2 := by linarith
      calc (1 / 2 : ℝ) = Real.sqrt ((1 / 2) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
        _ ≤ Real.sqrt (1 - ρ ^ 2) := Real.sqrt_le_sqrt h1
    nlinarith
  have hdens : bivGaussDensity ρ x y ≤ Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8) := by
    unfold bivGaussDensity
    calc _ ≤ 1 * (Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8)) :=
          mul_le_mul hpref_le hexp_le (Real.exp_pos _).le zero_le_one
      _ = Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8) := one_mul _
  have hinv_le : (1 - ρ ^ 2)⁻¹ ≤ 3 := by
    rw [inv_le_comm₀ hs_pos (by norm_num)]; linarith
  have hdy : |bivGaussDensityDerivY ρ x y| ≤
      4 * (1 + |x|) * (1 + |y|) * (Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8)) := by
    unfold bivGaussDensityDerivY
    rw [abs_mul, abs_neg, abs_div, abs_of_pos hs_pos, abs_of_nonneg (bivGaussDensity_nonneg ρ x y)]
    have hnum_le : |y - ρ * x| ≤ (1 + |x|) * (1 + |y|) := by
      have h1 : |y - ρ * x| ≤ |y| + |ρ| * |x| := by
        calc |y - ρ * x| ≤ |y| + |ρ * x| := abs_sub _ _
          _ = |y| + |ρ| * |x| := by rw [abs_mul]
      nlinarith [abs_nonneg x, abs_nonneg y]
    have hfac : |y - ρ * x| / (1 - ρ ^ 2) ≤ 4 * (1 + |x|) * (1 + |y|) := by
      rw [div_eq_mul_inv]
      calc |y - ρ * x| * (1 - ρ ^ 2)⁻¹ ≤ ((1 + |x|) * (1 + |y|)) * 3 :=
            mul_le_mul hnum_le hinv_le (by positivity) (by positivity)
        _ ≤ 4 * (1 + |x|) * (1 + |y|) := by nlinarith [abs_nonneg x, abs_nonneg y]
    exact mul_le_mul hfac hdens (bivGaussDensity_nonneg _ _ _) (by positivity)
  have hdrho : |bivGaussDensityDerivRho ρ x y| ≤
      32 * (1 + x ^ 2) * (1 + y ^ 2) * (Real.exp (-x ^ 2 / 8) * Real.exp (-y ^ 2 / 8)) := by
    unfold bivGaussDensityDerivRho
    rw [abs_mul, abs_of_nonneg (bivGaussDensity_nonneg ρ x y)]
    have h1 : |ρ / (1 - ρ ^ 2)| ≤ 3 := by
      rw [abs_div, abs_of_pos hs_pos, div_eq_mul_inv]
      nlinarith [abs_nonneg ρ]
    have h2 : |(x - ρ * y) * (y - ρ * x)| ≤ 2 * (1 + x ^ 2) * (1 + y ^ 2) := by
      have ha : |x - ρ * y| ≤ |x| + |y| := by
        calc |x - ρ * y| ≤ |x| + |ρ| * |y| := by simpa [abs_mul] using abs_sub x (ρ * y)
          _ ≤ |x| + |y| := by nlinarith [abs_nonneg y]
      have hb : |y - ρ * x| ≤ |x| + |y| := by
        calc |y - ρ * x| ≤ |y| + |ρ| * |x| := by simpa [abs_mul] using abs_sub y (ρ * x)
          _ ≤ |x| + |y| := by nlinarith [abs_nonneg x]
      rw [abs_mul]
      calc |x - ρ * y| * |y - ρ * x| ≤ (|x| + |y|) * (|x| + |y|) :=
            mul_le_mul ha hb (abs_nonneg _) (by positivity)
        _ ≤ 2 * (x ^ 2 + y ^ 2) := by nlinarith [sq_nonneg (|x| - |y|), sq_abs x, sq_abs y]
        _ ≤ 2 * (1 + x ^ 2) * (1 + y ^ 2) := by nlinarith [sq_nonneg x, sq_nonneg y]
    have h3 : |(x - ρ * y) * (y - ρ * x) / (1 - ρ ^ 2) ^ 2| ≤ 18 * (1 + x ^ 2) * (1 + y ^ 2) := by
      rw [abs_div, abs_of_pos (sq_pos_of_pos hs_pos), div_eq_mul_inv, ← inv_pow]
      have hinv2 : ((1 - ρ ^ 2)⁻¹) ^ 2 ≤ 9 := by
        calc ((1 - ρ ^ 2)⁻¹) ^ 2 ≤ 3 ^ 2 := pow_le_pow_left₀ (by positivity) hinv_le 2
          _ = 9 := by norm_num
      calc |(x - ρ * y) * (y - ρ * x)| * ((1 - ρ ^ 2)⁻¹) ^ 2
          ≤ (2 * (1 + x ^ 2) * (1 + y ^ 2)) * 9 := mul_le_mul h2 hinv2 (by positivity) (by positivity)
        _ = 18 * (1 + x ^ 2) * (1 + y ^ 2) := by ring
    have hsum : |ρ / (1 - ρ ^ 2) + (x - ρ * y) * (y - ρ * x) / (1 - ρ ^ 2) ^ 2| ≤
        32 * (1 + x ^ 2) * (1 + y ^ 2) := by
      have htri := abs_add_le (ρ / (1 - ρ ^ 2)) ((x - ρ * y) * (y - ρ * x) / (1 - ρ ^ 2) ^ 2)
      nlinarith [sq_nonneg x, sq_nonneg y]
    exact mul_le_mul hsum hdens (bivGaussDensity_nonneg _ _ _) (by positivity)
  exact ⟨hdens, hdy, hdrho⟩

private lemma integrable_one_add_sq_exp_neg_div_eight :
    Integrable (fun x : ℝ => (1 + x ^ 2) * Real.exp (-x ^ 2 / 8)) volume := by
  have hb : (0 : ℝ) < 1 / 16 := by norm_num
  have hdom : Integrable (fun x : ℝ => 17 * Real.exp (-(1 / 16 : ℝ) * x ^ 2)) volume :=
    (integrable_exp_neg_mul_sq hb).const_mul 17
  refine Integrable.mono' hdom
    ((continuous_const.add (continuous_id.pow 2)).mul (Real.continuous_exp.comp (by fun_prop))).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le)]
  have hsplit : Real.exp (-x ^ 2 / 8) = Real.exp (-x ^ 2 / 16) * Real.exp (-(1 / 16 : ℝ) * x ^ 2) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [hsplit, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
  have hexp : 1 + x ^ 2 / 16 ≤ Real.exp (x ^ 2 / 16) := by linarith [Real.add_one_le_exp (x ^ 2 / 16)]
  rw [show Real.exp (-x ^ 2 / 16) = (Real.exp (x ^ 2 / 16))⁻¹ by rw [← Real.exp_neg]; congr 1; ring,
    ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
  nlinarith [sq_nonneg x]

private lemma tendsto_one_add_abs_mul_exp_zero_atTop :
    Tendsto (fun x : ℝ => (1 + |x|) * Real.exp (-x ^ 2 / 8)) atTop (nhds 0) := by
  refine squeeze_zero' (Filter.Eventually.of_forall fun _ => by positivity) ?_
    (show Tendsto (fun x : ℝ => 16 * x⁻¹) atTop (nhds 0) by
      simpa using tendsto_inv_atTop_zero.const_mul (16 : ℝ))
  filter_upwards [eventually_ge_atTop (1 : ℝ)] with x hx
  have habs : |x| = x := abs_of_pos (by linarith)
  rw [habs, show Real.exp (-x ^ 2 / 8) = (Real.exp (x ^ 2 / 8))⁻¹ by rw [← Real.exp_neg]; congr 1; ring]
  have hexp : x ^ 2 / 8 ≤ Real.exp (x ^ 2 / 8) := by linarith [Real.add_one_le_exp (x ^ 2 / 8)]
  have hxpos : 0 < x := by linarith
  have h1 : (Real.exp (x ^ 2 / 8))⁻¹ ≤ (x ^ 2 / 8)⁻¹ :=
    inv_anti₀ (by positivity) hexp
  calc (1 + x) * (Real.exp (x ^ 2 / 8))⁻¹ ≤ (2 * x) * (x ^ 2 / 8)⁻¹ :=
        mul_le_mul (by linarith) h1 (by positivity) (by positivity)
    _ = 16 * x⁻¹ := by field_simp [hxpos.ne']; ring

private lemma tendsto_one_add_abs_mul_exp_zero_atBot :
    Tendsto (fun x : ℝ => (1 + |x|) * Real.exp (-x ^ 2 / 8)) atBot (nhds 0) := by
  have h := tendsto_one_add_abs_mul_exp_zero_atTop.comp tendsto_neg_atBot_atTop
  refine h.congr fun x => ?_
  simp [abs_neg]

/-- 1D bivariate Gaussian Slepian integration-by-parts identity:
`∫ x, ∫ y, bivGaussDensityDerivRho ρ x y * φ x * ψ y = ∫ x, ∫ y, bivGaussDensity ρ x y * φ' x * ψ' y`. -/
lemma bivGaussDensity_deriv_ibp {ρ : ℝ} (hρ : |ρ| ≤ 3 / 4)
    {φ φ' ψ ψ' : ℝ → ℝ} {M : ℝ} (hM : 0 ≤ M)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hψ : ∀ y, HasDerivAt ψ (ψ' y) y)
    (hφ'_cont : Continuous φ') (hψ'_cont : Continuous ψ')
    (hbd : ∀ t, |φ t| ≤ M ∧ |φ' t| ≤ M ∧ |ψ t| ≤ M ∧ |ψ' t| ≤ M) :
    ∫ x, (∫ y, bivGaussDensityDerivRho ρ x y * φ x * ψ y ∂volume) ∂volume =
      ∫ x, (∫ y, bivGaussDensity ρ x y * φ' x * ψ' y ∂volume) ∂volume := by
  have hρ_lt : |ρ| < 1 := by linarith
  have hφ_cont : Continuous φ := continuous_iff_continuousAt.mpr fun x => (hφ x).continuousAt
  have hψ_cont : Continuous ψ := continuous_iff_continuousAt.mpr fun y => (hψ y).continuousAt
  have hdens_cont : Continuous (fun p : ℝ × ℝ => bivGaussDensity ρ p.1 p.2) := by
    unfold bivGaussDensity; fun_prop
  have hdy_cont : Continuous (fun p : ℝ × ℝ => bivGaussDensityDerivY ρ p.1 p.2) := by
    unfold bivGaussDensityDerivY bivGaussDensity; fun_prop
  have hdr_cont : Continuous (fun p : ℝ × ℝ => bivGaussDensityDerivRho ρ p.1 p.2) := by
    unfold bivGaussDensityDerivRho bivGaussDensity; fun_prop
  have h_env_int : Integrable (fun x : ℝ => (1 + x ^ 2) * Real.exp (-x ^ 2 / 8)) volume :=
    integrable_one_add_sq_exp_neg_div_eight
  have hexp_int : Integrable (fun x : ℝ => Real.exp (-x ^ 2 / 8)) volume :=
    Integrable.mono' h_env_int (Real.continuous_exp.comp (by fun_prop)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
        nlinarith [sq_nonneg x, Real.exp_pos (-x ^ 2 / 8)])
  have h1abs_int : Integrable (fun x : ℝ => (1 + |x|) * Real.exp (-x ^ 2 / 8)) volume :=
    Integrable.mono' (h_env_int.const_mul 2)
      ((continuous_const.add continuous_abs).mul (Real.continuous_exp.comp (by fun_prop))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le)]
        have h1 : 1 + |x| ≤ 2 * (1 + x ^ 2) := by nlinarith [sq_nonneg (|x| - 1), sq_abs x]
        have := mul_le_mul_of_nonneg_right h1 (Real.exp_pos (-x ^ 2 / 8)).le
        linarith)
  have hjoint_dr : Integrable (fun p : ℝ × ℝ => bivGaussDensityDerivRho ρ p.1 p.2 * φ p.1 * ψ p.2)
      (volume.prod volume) := by
    refine Integrable.mono' ((h_env_int.mul_prod h_env_int).const_mul (32 * M * M))
      ((hdr_cont.mul (hφ_cont.comp continuous_fst)).mul (hψ_cont.comp continuous_snd)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_mul]
    have h1 := (bivGaussDensity_envelope hρ p.1 p.2).2.2
    have h2 := mul_le_mul (mul_le_mul h1 (hbd p.1).1 (abs_nonneg _) (by positivity))
      (hbd p.2).2.2.1 (abs_nonneg _) (by positivity)
    linarith
  have hjoint_dy : Integrable (fun p : ℝ × ℝ => bivGaussDensityDerivY ρ p.1 p.2 * φ' p.1 * ψ p.2)
      (volume.prod volume) := by
    refine Integrable.mono' ((h1abs_int.mul_prod h1abs_int).const_mul (4 * M * M))
      ((hdy_cont.mul (hφ'_cont.comp continuous_fst)).mul (hψ_cont.comp continuous_snd)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_mul]
    have h1 := (bivGaussDensity_envelope hρ p.1 p.2).2.1
    have h2 := mul_le_mul (mul_le_mul h1 (hbd p.1).2.1 (abs_nonneg _) (by positivity))
      (hbd p.2).2.2.1 (abs_nonneg _) (by positivity)
    linarith
  -- Step 1: Fubini to put `x` inside, then 1D IBP in `x`!
  rw [MeasureTheory.integral_integral_swap hjoint_dr]
  have hstep_x : ∀ y : ℝ,
      ∫ x, bivGaussDensityDerivRho ρ x y * φ x * ψ y ∂volume =
        -(∫ x, bivGaussDensityDerivY ρ x y * φ' x * ψ y ∂volume) := fun y => by
    have hrew1 : (fun x => bivGaussDensityDerivRho ρ x y * φ x * ψ y) =
        fun x => ψ y * (bivGaussDensityDerivRho ρ x y * φ x) := funext fun x => by ring
    have hrew2 : (fun x => bivGaussDensityDerivY ρ x y * φ' x * ψ y) =
        fun x => ψ y * (bivGaussDensityDerivY ρ x y * φ' x) := funext fun x => by ring
    rw [hrew1, hrew2, integral_const_mul, integral_const_mul, ← mul_neg]
    congr 1
    refine integral_mul_deriv_ibp
      (fun x => bivGaussDensityDerivY_hasDerivAt_x hρ_lt x y) hφ
      (hdr_cont.comp (continuous_id.prodMk continuous_const)) hφ'_cont ?_ ?_ ?_ ?_
    · refine Integrable.mono' (h_env_int.const_mul (32 * (1 + y ^ 2) * Real.exp (-y ^ 2 / 8) * M))
        ((hdr_cont.comp (continuous_id.prodMk continuous_const)).mul hφ_cont).aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_mul]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).2.2 (hbd x).1 (abs_nonneg _) (by positivity)
      linarith
    · refine Integrable.mono' (h1abs_int.const_mul (4 * (1 + |y|) * Real.exp (-y ^ 2 / 8) * M))
        ((hdy_cont.comp (continuous_id.prodMk continuous_const)).mul hφ'_cont).aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_mul]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).2.1 (hbd x).2.1 (abs_nonneg _) (by positivity)
      linarith
    · refine squeeze_zero_norm (a := fun x => (4 * (1 + |y|) * Real.exp (-y ^ 2 / 8) * M) *
          ((1 + |x|) * Real.exp (-x ^ 2 / 8))) (fun x => ?_)
        (by simpa using tendsto_one_add_abs_mul_exp_zero_atTop.const_mul _)
      rw [Real.norm_eq_abs, abs_mul]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).2.1 (hbd x).1 (abs_nonneg _) (by positivity)
      linarith
    · refine squeeze_zero_norm (a := fun x => (4 * (1 + |y|) * Real.exp (-y ^ 2 / 8) * M) *
          ((1 + |x|) * Real.exp (-x ^ 2 / 8))) (fun x => ?_)
        (by simpa using tendsto_one_add_abs_mul_exp_zero_atBot.const_mul _)
      rw [Real.norm_eq_abs, abs_mul]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).2.1 (hbd x).1 (abs_nonneg _) (by positivity)
      linarith
  simp_rw [hstep_x]
  rw [integral_neg, ← MeasureTheory.integral_integral_swap hjoint_dy]
  -- Step 2: 1D IBP in `y` (canceling the minus sign)!
  have hstep_y : ∀ x : ℝ,
      ∫ y, bivGaussDensityDerivY ρ x y * φ' x * ψ y ∂volume =
        -(∫ y, bivGaussDensity ρ x y * φ' x * ψ' y ∂volume) := fun x => by
    have hrew1 : (fun y => bivGaussDensityDerivY ρ x y * φ' x * ψ y) =
        fun y => φ' x * (bivGaussDensityDerivY ρ x y * ψ y) := funext fun y => by ring
    have hrew2 : (fun y => bivGaussDensity ρ x y * φ' x * ψ' y) =
        fun y => φ' x * (bivGaussDensity ρ x y * ψ' y) := funext fun y => by ring
    rw [hrew1, hrew2, integral_const_mul, integral_const_mul, ← mul_neg]
    congr 1
    refine integral_mul_deriv_ibp
      (fun y => bivGaussDensity_hasDerivAt_y hρ_lt x y) hψ
      (hdy_cont.comp (continuous_const.prodMk continuous_id)) hψ'_cont ?_ ?_ ?_ ?_
    · refine Integrable.mono' (h1abs_int.const_mul (4 * (1 + |x|) * Real.exp (-x ^ 2 / 8) * M))
        ((hdy_cont.comp (continuous_const.prodMk continuous_id)).mul hψ_cont).aestronglyMeasurable
        (Filter.Eventually.of_forall fun y => ?_)
      rw [Real.norm_eq_abs, abs_mul]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).2.1 (hbd y).2.2.1 (abs_nonneg _) (by positivity)
      linarith
    · refine Integrable.mono' (hexp_int.const_mul (Real.exp (-x ^ 2 / 8) * M))
        ((hdens_cont.comp (continuous_const.prodMk continuous_id)).mul hψ'_cont).aestronglyMeasurable
        (Filter.Eventually.of_forall fun y => ?_)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (bivGaussDensity_nonneg ρ x y)]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).1 (hbd y).2.2.2 (abs_nonneg _) (by positivity)
      linarith
    · refine squeeze_zero_norm (a := fun y => (Real.exp (-x ^ 2 / 8) * M) * ((1 + |y|) * Real.exp (-y ^ 2 / 8)))
        (fun y => ?_) (by simpa using tendsto_one_add_abs_mul_exp_zero_atTop.const_mul _)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (bivGaussDensity_nonneg ρ x y)]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).1 (hbd y).2.2.1 (abs_nonneg _) (by positivity)
      have h2 : Real.exp (-y ^ 2 / 8) ≤ (1 + |y|) * Real.exp (-y ^ 2 / 8) := by
        nlinarith [abs_nonneg y, Real.exp_pos (-y ^ 2 / 8)]
      have h3 : 0 ≤ Real.exp (-x ^ 2 / 8) * M := by positivity
      nlinarith
    · refine squeeze_zero_norm (a := fun y => (Real.exp (-x ^ 2 / 8) * M) * ((1 + |y|) * Real.exp (-y ^ 2 / 8)))
        (fun y => ?_) (by simpa using tendsto_one_add_abs_mul_exp_zero_atBot.const_mul _)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (bivGaussDensity_nonneg ρ x y)]
      have h1 := mul_le_mul (bivGaussDensity_envelope hρ x y).1 (hbd y).2.2.1 (abs_nonneg _) (by positivity)
      have h2 : Real.exp (-y ^ 2 / 8) ≤ (1 + |y|) * Real.exp (-y ^ 2 / 8) := by
        nlinarith [abs_nonneg y, Real.exp_pos (-y ^ 2 / 8)]
      have h3 : 0 ≤ Real.exp (-x ^ 2 / 8) * M := by positivity
      nlinarith
  simp_rw [hstep_y]
  rw [integral_neg, neg_neg]

/-- Diagonal linear change of variables on `Fin d → ℝ` for `volume`:
`∫ z, f (fun j => c j * z j) ∂volume = (∏ j, c j)⁻¹ * ∫ v, f v ∂volume` when `∀ j, 0 < c j`. -/
lemma integral_comp_diag_mul {d : ℕ} {c : Fin d → ℝ} (hc : ∀ j, 0 < c j)
    (f : (Fin d → ℝ) → ℝ) :
    ∫ z : Fin d → ℝ, f (fun j => c j * z j) ∂volume =
      (∏ j : Fin d, c j)⁻¹ * ∫ v : Fin d → ℝ, f v ∂volume := by
  let e : (Fin d → ℝ) ≃ₗ[ℝ] (Fin d → ℝ) :=
    { toFun := fun z j => c j * z j
      invFun := fun v j => (c j)⁻¹ * v j
      left_inv := fun z => by funext j; field_simp [(hc j).ne']
      right_inv := fun v => by funext j; field_simp [(hc j).ne']
      map_add' := fun x y => by funext j; simp only [Pi.add_apply]; ring
      map_smul' := fun r x => by funext j; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; ring }
  have hdet : LinearMap.det (e.symm : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) = (∏ j : Fin d, c j)⁻¹ := by
    rw [← LinearMap.det_toMatrix (Pi.basisFun ℝ (Fin d))]
    have hmat : LinearMap.toMatrix (Pi.basisFun ℝ (Fin d)) (Pi.basisFun ℝ (Fin d))
        (e.symm : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) = Matrix.diagonal (fun j => (c j)⁻¹) := by
      ext i j
      simp [Matrix.diagonal, e, Pi.single_apply]
    rw [hmat, Matrix.det_diagonal, Finset.prod_inv_distrib]
  have hmap : Measure.map e (volume : Measure (Fin d → ℝ)) =
      ENNReal.ofReal ((∏ j : Fin d, c j)⁻¹) • (volume : Measure (Fin d → ℝ)) := by
    ext s hs
    have he_meas : Measurable (e : (Fin d → ℝ) → (Fin d → ℝ)) :=
      e.toContinuousLinearEquiv.continuous.measurable
    rw [Measure.map_apply he_meas hs,
      Measure.addHaar_preimage_linearEquiv volume e s, hdet,
      abs_of_pos (inv_pos.mpr (Finset.prod_pos fun j _ => hc j)), Measure.smul_apply, smul_eq_mul]
  have hemb : MeasurableEmbedding (e : (Fin d → ℝ) → (Fin d → ℝ)) :=
    e.toContinuousLinearEquiv.toHomeomorph.measurableEmbedding
  have h1 : ∫ v, f v ∂(Measure.map e volume) = ∫ z, f (e z) ∂volume :=
    hemb.integral_map f
  rw [hmap, integral_smul_measure, ENNReal.toReal_ofReal (inv_nonneg.mpr (Finset.prod_nonneg fun j _ => (hc j).le)), smul_eq_mul] at h1
  exact h1.symm

/-- Exact Lebesgue density representation of the `d`-dimensional correlated Gaussian pair
`(W, corrGauss ρ W Z)` for `∀ j, |ρ j| < 1`. -/
lemma corrGauss_integral_eq_prod_bivDensity {d : ℕ} {ρ : Fin d → ℝ}
    (hρ : ∀ j : Fin d, |ρ j| < 1)
    {Φ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ}
    (_hΦ_cont : Continuous (Function.uncurry Φ))
    {M : ℝ} (_hM : 0 ≤ M) (_hΦ_bd : ∀ w v, |Φ w v| ≤ M) :
    ∫ w, (∫ z, Φ w (corrGauss ρ w z) ∂stdGauss d) ∂stdGauss d =
      ∫ w : Fin d → ℝ, (∫ v : Fin d → ℝ,
        (∏ j : Fin d, bivGaussDensity (ρ j) (w j) (v j)) * Φ (WithLp.toLp 2 w) (WithLp.toLp 2 v) ∂volume) ∂volume := by
  have hs_pos : ∀ j : Fin d, 0 < Real.sqrt (1 - ρ j ^ 2) := fun j =>
    Real.sqrt_pos.mpr (by
      have h1 : ρ j ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg (ρ j), hρ j]
      linarith)
  have hvol_toLp : MeasurePreserving (MeasurableEquiv.toLp 2 (Fin d → ℝ))
      (volume : Measure (Fin d → ℝ)) (volume : Measure (EuclideanSpace ℝ (Fin d))) :=
    PiLp.volume_preserving_toLp (Fin d)
  have hdens_prod : ∀ x : Fin d → ℝ,
      stdGaussDensity d (WithLp.toLp 2 x) =
        ∏ j : Fin d, (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-x j ^ 2 / 2) := fun x => by
    unfold stdGaussDensity
    rw [EuclideanSpace.norm_sq_eq]
    have hnorm : ∑ j : Fin d, ‖(WithLp.toLp 2 x) j‖ ^ 2 = ∑ j : Fin d, x j ^ 2 :=
      Finset.sum_congr rfl fun j _ => by simp [Real.norm_eq_abs, sq_abs]
    rw [hnorm, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
      ← Real.exp_sum]
    congr 1
    · rw [← Real.rpow_natCast, Real.sqrt_eq_rpow, ← Real.rpow_neg (by positivity),
        ← Real.rpow_mul (by positivity)]
      congr 1; ring
    · congr 1
      rw [← Finset.sum_div, ← Finset.sum_neg_distrib]
  -- Rewrite outer and inner `stdGauss d` integrals to `volume` on `Fin d → ℝ`!
  have htoLp : ∀ x : Fin d → ℝ, MeasurableEquiv.toLp 2 (Fin d → ℝ) x = WithLp.toLp 2 x := fun _ => rfl
  rw [integral_stdGauss_eq_volume]
  rw [← hvol_toLp.integral_comp (MeasurableEquiv.toLp 2 (Fin d → ℝ)).measurableEmbedding]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  simp only [htoLp, smul_eq_mul]
  rw [integral_stdGauss_eq_volume,
    ← hvol_toLp.integral_comp (MeasurableEquiv.toLp 2 (Fin d → ℝ)).measurableEmbedding]
  simp only [htoLp, smul_eq_mul]
  rw [← integral_const_mul]
  have hcorr_rw : ∀ z : Fin d → ℝ,
      corrGauss ρ (WithLp.toLp 2 w) (WithLp.toLp 2 z) =
        WithLp.toLp 2 (fun j => ρ j * w j + Real.sqrt (1 - ρ j ^ 2) * z j) := fun z => by
    ext j; rfl
  simp_rw [hcorr_rw]
  -- Change variables `v j = ρ j * w j + √(1 - (ρ j)^2) * z j`!
  let f : (Fin d → ℝ) → ℝ := fun u =>
    stdGaussDensity d (WithLp.toLp 2 w) *
      stdGaussDensity d (WithLp.toLp 2 (fun j => (Real.sqrt (1 - ρ j ^ 2))⁻¹ * u j)) *
      Φ (WithLp.toLp 2 w) (WithLp.toLp 2 (fun j => ρ j * w j + u j))
  have hrew_z : (fun z : Fin d → ℝ =>
      stdGaussDensity d (WithLp.toLp 2 w) *
        (stdGaussDensity d (WithLp.toLp 2 z) *
          Φ (WithLp.toLp 2 w) (WithLp.toLp 2 (fun j => ρ j * w j + Real.sqrt (1 - ρ j ^ 2) * z j)))) =
      fun z => f (fun j => Real.sqrt (1 - ρ j ^ 2) * z j) := by
    funext z
    dsimp [f]
    have hinv : (fun j => (Real.sqrt (1 - ρ j ^ 2))⁻¹ * (Real.sqrt (1 - ρ j ^ 2) * z j)) = z := by
      funext j; field_simp [(hs_pos j).ne']
    rw [hinv]; ring
  rw [hrew_z, integral_comp_diag_mul hs_pos f, ← integral_const_mul]
  have hshift := MeasureTheory.integral_add_left_eq_self (μ := (volume : Measure (Fin d → ℝ)))
    (fun v : Fin d → ℝ =>
      (∏ j : Fin d, bivGaussDensity (ρ j) (w j) (v j)) * Φ (WithLp.toLp 2 w) (WithLp.toLp 2 v))
    (fun j => ρ j * w j)
  rw [← hshift]
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  dsimp only [f]
  have hprod_eq : (∏ j : Fin d, Real.sqrt (1 - ρ j ^ 2))⁻¹ *
      (stdGaussDensity d (WithLp.toLp 2 w) *
        stdGaussDensity d (WithLp.toLp 2 (fun j => (Real.sqrt (1 - ρ j ^ 2))⁻¹ * u j))) =
      ∏ j : Fin d, bivGaussDensity (ρ j) (w j) (ρ j * w j + u j) := by
    rw [hdens_prod w, hdens_prod _, ← Finset.prod_inv_distrib, ← Finset.prod_mul_distrib,
      ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun j _ => ?_
    unfold bivGaussDensity
    have hsj_pos : 0 < 1 - ρ j ^ 2 := by
      have : ρ j ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg (ρ j), hρ j]
      linarith
    have hsq1 : Real.sqrt (2 * Real.pi) ^ 2 = 2 * Real.pi := Real.sq_sqrt (by positivity)
    have hsq2 : Real.sqrt (1 - ρ j ^ 2) ^ 2 = 1 - ρ j ^ 2 := Real.sq_sqrt hsj_pos.le
    have hexp_eq : Real.exp (-w j ^ 2 / 2) * Real.exp (-((Real.sqrt (1 - ρ j ^ 2))⁻¹ * u j) ^ 2 / 2) =
        Real.exp (-(w j ^ 2 - 2 * ρ j * w j * (ρ j * w j + u j) + (ρ j * w j + u j) ^ 2) /
          (2 * (1 - ρ j ^ 2))) := by
      rw [← Real.exp_add]
      congr 1
      rw [mul_pow, inv_pow, hsq2]
      field_simp [hsj_pos.ne']
      ring
    have hpref_eq : (Real.sqrt (1 - ρ j ^ 2))⁻¹ * ((Real.sqrt (2 * Real.pi))⁻¹ * (Real.sqrt (2 * Real.pi))⁻¹) =
        (2 * Real.pi * Real.sqrt (1 - ρ j ^ 2))⁻¹ := by
      rw [← mul_inv, ← mul_inv, ← sq, hsq1, mul_comm]
    calc (Real.sqrt (1 - ρ j ^ 2))⁻¹ *
          (((Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-w j ^ 2 / 2)) *
            ((Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-((Real.sqrt (1 - ρ j ^ 2))⁻¹ * u j) ^ 2 / 2)))
        = ((Real.sqrt (1 - ρ j ^ 2))⁻¹ * ((Real.sqrt (2 * Real.pi))⁻¹ * (Real.sqrt (2 * Real.pi))⁻¹)) *
            (Real.exp (-w j ^ 2 / 2) * Real.exp (-((Real.sqrt (1 - ρ j ^ 2))⁻¹ * u j) ^ 2 / 2)) := by ring
      _ = (2 * Real.pi * Real.sqrt (1 - ρ j ^ 2))⁻¹ *
            Real.exp (-(w j ^ 2 - 2 * ρ j * w j * (ρ j * w j + u j) + (ρ j * w j + u j) ^ 2) /
              (2 * (1 - ρ j ^ 2))) := by rw [hpref_eq, hexp_eq]
  have hpi_add : (fun j => ρ j * w j + u j) = (fun j => ρ j * w j) + u := rfl
  rw [← hpi_add, ← mul_assoc, hprod_eq]

end BivariateGaussianIBP

/-! ### Part 4: Directional Hessian Derivative & Slepian Monotonicity on `[0, 1/2]` -/
section CorrMonotone

variable {d : ℕ}

/-- Pointwise directional partial derivative of `gaussMollifyGrad l ε` along `v` tested against `u`:
`∂_v ⟨gaussMollifyGrad l ε x, u⟩ = ε⁻² gaussHessBilin (l(ε·)) (ε⁻¹ x) u v`. -/
lemma hasDerivAt_gaussMollifyGrad_inner {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (x u v : EuclideanSpace ℝ (Fin d)) (t : ℝ) :
    HasDerivAt (fun s : ℝ => inner ℝ (gaussMollifyGrad l ε (x + s • v)) u)
      ((ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • (x + t • v)) u v) t := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
  have h1 := hasFDerivAt_gaussGrad_inner hsp (ε⁻¹ • (x + t • v)) u
  have hline : HasDerivAt (fun s : ℝ => ε⁻¹ • (x + s • v)) (ε⁻¹ • v) t := by
    have hrew : (fun s : ℝ => ε⁻¹ • (x + s • v)) = fun s => ε⁻¹ • x + s • (ε⁻¹ • v) := by
      funext s; rw [smul_add, smul_comm ε⁻¹ s v]
    rw [hrew]
    simpa using ((hasDerivAt_id t).smul_const (ε⁻¹ • v)).const_add (ε⁻¹ • x)
  have hcomp := (h1.comp_hasDerivAt t hline).const_mul ε⁻¹
  have hfun : (fun s : ℝ => ε⁻¹ * ((fun z => inner ℝ (gaussGrad (fun y => l (ε • y)) z) u) ∘
      fun t => ε⁻¹ • (x + t • v)) s) =
      fun s => inner ℝ (gaussMollifyGrad l ε (x + s • v)) u := by
    funext s
    simp only [Function.comp_apply]
    rw [gaussMollifyGrad_eq_gaussGrad l hε0.ne' (x + s • v), inner_smul_left, RCLike.conj_to_real]
  rw [hfun] at hcomp
  refine hcomp.congr_deriv ?_
  have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
      (l (ε • (ε⁻¹ • (x + t • v) + w)) * inner ℝ u w) • w) (stdGauss d) := by
    obtain ⟨hm, C, k, hC, hbd⟩ := hsp
    refine Integrable.mono' ((integrable_pow_one_add_norm d (k + 2)).const_mul
        (C * (1 + ‖ε⁻¹ • (x + t • v)‖) ^ k * ‖u‖))
      (((hm.comp (continuous_const.add continuous_id).measurable).mul
        (innerSL ℝ u).continuous.measurable).smul measurable_id).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [norm_smul, Real.norm_eq_abs, abs_mul]
    have htri : 1 + ‖ε⁻¹ • (x + t • v) + w‖ ≤ (1 + ‖ε⁻¹ • (x + t • v)‖) * (1 + ‖w‖) := by
      have := norm_add_le (ε⁻¹ • (x + t • v)) w; nlinarith [norm_nonneg (ε⁻¹ • (x + t • v)), norm_nonneg w]
    have ha : |l (ε • (ε⁻¹ • (x + t • v) + w))| ≤ C * (1 + ‖ε⁻¹ • (x + t • v)‖) ^ k * (1 + ‖w‖) ^ k := by
      calc _ ≤ C * (1 + ‖ε⁻¹ • (x + t • v) + w‖) ^ k := hbd _
        _ ≤ C * ((1 + ‖ε⁻¹ • (x + t • v)‖) * (1 + ‖w‖)) ^ k :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htri k) hC
        _ = C * (1 + ‖ε⁻¹ • (x + t • v)‖) ^ k * (1 + ‖w‖) ^ k := by rw [mul_pow]; ring
    have hb : |inner ℝ u w| * ‖w‖ ≤ ‖u‖ * (1 + ‖w‖) ^ 2 := by
      have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg u, norm_nonneg w]
    rw [pow_add]; linarith [mul_le_mul ha hb (by positivity) (by positivity)]
  simp only [sub_apply, _root_.smul_apply, innerSL_apply_apply, smul_eq_mul, inner_smul_right]
  rw [real_inner_comm v, show inner ℝ v _ = innerSL ℝ v _ from rfl,
    ← (innerSL ℝ v).integral_comp_comm hint_w]
  have hfac : ε⁻¹ * (ε⁻¹ * ∫ x_1, innerSL ℝ v ((l (ε • (ε⁻¹ • (x + t • v) + x_1)) * inner ℝ u x_1) • x_1) ∂stdGauss d -
      gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • (x + t • v)) * (ε⁻¹ * inner ℝ u v)) =
      ε⁻¹ ^ 2 * ((∫ x_1, innerSL ℝ v ((l (ε • (ε⁻¹ • (x + t • v) + x_1)) * inner ℝ u x_1) • x_1) ∂stdGauss d) -
        gaussSmooth (fun y => l (ε • y)) (ε⁻¹ • (x + t • v)) * inner ℝ u v) := by ring
  rw [hfac]
  congr 1
  dsimp [gaussHessBilin, gaussSmooth]
  change (∫ w, innerSL ℝ v ((l (ε • (ε⁻¹ • (x + t • v) + w)) * inner ℝ u w) • w) ∂stdGauss d) -
      (∫ w, l (ε • (ε⁻¹ • (x + t • v) + w)) ∂stdGauss d) * inner ℝ u v = _
  rw [← integral_mul_const, ← integral_sub ((innerSL ℝ v).integrable_comp hint_w)
    ((integrable_hasPolyGrowth_shift hsp (ε⁻¹ • (x + t • v))).mul_const _)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  simp only [innerSL_apply_apply, inner_smul_right]
  ring

/-- Continuity of `x ↦ ε⁻² gaussHessBilin (l(ε·)) (ε⁻¹ x) u v`. -/
lemma continuous_gaussMollifyHess {l : EuclideanSpace ℝ (Fin d) → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |l x - l y| ≤ K * ‖x - y‖)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (u v : EuclideanSpace ℝ (Fin d)) :
    Continuous (fun x => (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • x) u v) := by
  have hl_poly := hasPolyGrowth_of_lipschitz hK hlip
  have hsp := hasPolyGrowth_comp_smul hl_poly (by rw [abs_of_pos hε0]; exact hε1)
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

private lemma norm_euclideanSingle_one {n : ℕ} (i : Fin n) :
    ‖(EuclideanSpace.single i (1 : ℝ) : EuclideanSpace ℝ (Fin n))‖ = 1 := by
  simp

private lemma finset_prod_le_prod_nonneg {ι : Type*} [DecidableEq ι] {s : Finset ι} {f g : ι → ℝ}
    (h0 : ∀ i ∈ s, 0 ≤ f i) (h1 : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha]
      refine mul_le_mul (h1 a (Finset.mem_insert_self a s))
        (ih (fun i hi => h0 i (Finset.mem_insert_of_mem hi)) (fun i hi => h1 i (Finset.mem_insert_of_mem hi)))
        (Finset.prod_nonneg fun i hi => h0 i (Finset.mem_insert_of_mem hi))
        (le_trans (h0 a (Finset.mem_insert_self a s)) (h1 a (Finset.mem_insert_self a s)))

private def prod4Equiv (α β γ δ : Type*) [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] [MeasurableSpace δ] :
    ((α × β) × (γ × δ)) ≃ᵐ ((α × γ) × (β × δ)) :=
  (MeasurableEquiv.prodAssoc).trans
    (((MeasurableEquiv.refl α).prodCongr
      ((MeasurableEquiv.prodAssoc).symm.trans
        (((MeasurableEquiv.prodComm).prodCongr (MeasurableEquiv.refl δ)).trans
          (MeasurableEquiv.prodAssoc)))).trans
      (MeasurableEquiv.prodAssoc).symm)

private lemma measurePreserving_prod4 {α β γ δ : Type*} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] [MeasurableSpace δ]
    (μ : Measure α) (ν : Measure β) (ρ : Measure γ) (τ : Measure δ)
    [SFinite μ] [SFinite ν] [SFinite ρ] [SFinite τ] :
    MeasurePreserving (prod4Equiv α β γ δ) ((μ.prod ν).prod (ρ.prod τ)) ((μ.prod ρ).prod (ν.prod τ)) := by
  have h1 : MeasurePreserving (MeasurableEquiv.prodAssoc : ((α × β) × (γ × δ)) ≃ᵐ (α × (β × (γ × δ))))
      ((μ.prod ν).prod (ρ.prod τ)) (μ.prod (ν.prod (ρ.prod τ))) :=
    MeasureTheory.measurePreserving_prodAssoc μ ν (ρ.prod τ)
  have h2a : MeasurePreserving (MeasurableEquiv.prodAssoc : ((β × γ) × δ) ≃ᵐ (β × (γ × δ))).symm
      (ν.prod (ρ.prod τ)) ((ν.prod ρ).prod τ) :=
    (MeasureTheory.measurePreserving_prodAssoc ν ρ τ).symm
  have h2b : MeasurePreserving ((MeasurableEquiv.prodComm : (β × γ) ≃ᵐ (γ × β)).prodCongr (MeasurableEquiv.refl δ))
      ((ν.prod ρ).prod τ) ((ρ.prod ν).prod τ) :=
    (Measure.measurePreserving_swap (μ := ν) (ν := ρ)).prod (MeasurePreserving.id τ)
  have h2c : MeasurePreserving (MeasurableEquiv.prodAssoc : ((γ × β) × δ) ≃ᵐ (γ × (β × δ)))
      ((ρ.prod ν).prod τ) (ρ.prod (ν.prod τ)) :=
    MeasureTheory.measurePreserving_prodAssoc ρ ν τ
  have h2 : MeasurePreserving ((MeasurableEquiv.refl α).prodCongr
        ((MeasurableEquiv.prodAssoc).symm.trans
          (((MeasurableEquiv.prodComm).prodCongr (MeasurableEquiv.refl δ)).trans
            (MeasurableEquiv.prodAssoc))))
      (μ.prod (ν.prod (ρ.prod τ))) (μ.prod (ρ.prod (ν.prod τ))) :=
    (MeasurePreserving.id μ).prod ((h2a.trans h2b).trans h2c)
  have h3 : MeasurePreserving (MeasurableEquiv.prodAssoc : ((α × γ) × (β × δ)) ≃ᵐ (α × (γ × (β × δ)))).symm
      (μ.prod (ρ.prod (ν.prod τ))) ((μ.prod ρ).prod (ν.prod τ)) :=
    (MeasureTheory.measurePreserving_prodAssoc μ ρ (ν.prod τ)).symm
  exact (h1.trans h2).trans h3

private lemma prod4Equiv_symm_apply {α β γ δ : Type*} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] [MeasurableSpace δ] (p : (α × γ) × (β × δ)) :
    (prod4Equiv α β γ δ).symm p = ((p.1.1, p.2.1), (p.1.2, p.2.2)) := rfl

private lemma mollifyHessMat_posSemidef {d : ℕ} {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf_poly : HasPolyGrowth f) (hf_conv : ConvexOn ℝ Set.univ f)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (U : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d))
    (x : EuclideanSpace ℝ (Fin d)) :
    (Matrix.of fun i k : Fin d =>
      (ε⁻¹) ^ 2 * gaussHessBilin (fun y => f (ε • y)) (ε⁻¹ • U x)
        (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1))).PosSemidef := by
  let M : Matrix (Fin d) (Fin d) ℝ := Matrix.of fun i k =>
    (ε⁻¹) ^ 2 * gaussHessBilin (fun y => f (ε • y)) (ε⁻¹ • U x)
      (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1))
  change M.PosSemidef
  rw [posSemidef_iff_isHermitian_and_quad]
  have hsp := hasPolyGrowth_comp_smul hf_poly (by rw [abs_of_pos hε0]; exact hε1)
  have hconv_s : ConvexOn ℝ Set.univ (fun y => f (ε • y)) := by
    refine ⟨convex_univ, fun a _ b _ s t hs ht hst => ?_⟩
    dsimp only
    rw [show ε • (s • a + t • b) = s • (ε • a) + t • (ε • b) by rw [smul_add, smul_comm ε s a, smul_comm ε t b]]
    exact hf_conv.2 (Set.mem_univ _) (Set.mem_univ _) hs ht hst
  have hH : M.IsHermitian := by
    ext i k; simp only [Matrix.conjTranspose_apply, star_trivial, M, Matrix.of_apply]
    congr 1; unfold gaussHessBilin
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    rw [real_inner_comm (U (EuclideanSpace.single k 1)) (U (EuclideanSpace.single i 1))]; ring
  refine ⟨hH, fun ξ => ?_⟩
  let G : Matrix (Fin d) (Fin d) ℝ := gaussHessMat (fun y => f (ε • y)) (ε⁻¹ • U x)
  have hUξ : U ξ = ∑ i : Fin d, ξ i • U (EuclideanSpace.single i 1) := by
    have hξ : ξ = ∑ i : Fin d, ξ i • EuclideanSpace.single i (1 : ℝ) := by
      ext k; simp [Finset.sum_apply, Pi.single_apply]
    conv_lhs => rw [hξ]; rw [map_sum]
    exact Finset.sum_congr rfl fun i _ => map_smul U (ξ i) _
  have hG_sum : ∀ (s : Finset (Fin d)) (g : Fin d → EuclideanSpace ℝ (Fin d)),
      matApply G (∑ k ∈ s, g k) = ∑ k ∈ s, matApply G (g k) := by
    intro s g; classical
    induction s using Finset.induction_on with
    | empty => simp [matApply_zero_vec]
    | insert a s ha ih => rw [Finset.sum_insert ha, matApply_add, ih, Finset.sum_insert ha]
  have hq : inner ℝ ξ (matApply M ξ) = (ε⁻¹) ^ 2 * inner ℝ (U ξ) (matApply G (U ξ)) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [dotProduct, star_trivial, matApply_apply, M, Matrix.of_apply]
    have hRHS : inner ℝ (U ξ) (matApply G (U ξ)) =
        ∑ i : Fin d, ∑ k : Fin d, ξ i * ξ k * inner ℝ (U (EuclideanSpace.single i 1))
          (matApply G (U (EuclideanSpace.single k 1))) := by
      conv_lhs => rw [hUξ]
      rw [hG_sum, sum_inner]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [inner_smul_left, RCLike.conj_to_real, inner_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [matApply_smul, inner_smul_right]; ring
    rw [hRHS, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [inner_matApply_gaussHessMat hsp (ε⁻¹ • U x) _ _]; ring
  rw [hq, inner_matApply_gaussHessMat hsp (ε⁻¹ • U x) (U ξ) (U ξ)]
  exact mul_nonneg (sq_nonneg _) (gaussHessBilin_nonneg_of_convex hsp hconv_s _ _)

/-- **Slepian Monotonicity for Mollified Convex Functions (Section 6.3)**:
for convex Lipschitz `l, h`, `0 < ε ≤ 1`, orthogonal isometries `U, E`, `0 ≤ γ i ≤ 1`, `cNorm ≥ 0`,
let `F(w) = U⁻¹(∇ l_ε(U w))` and `G(v)_i = cNorm * γ_i * (E⁻¹(∇ h_ε(E v)))_i`.
Then `b(r) = E[⟨F(W), G(corrGauss (r • γ) W Z)⟩]` is nondecreasing on `[0, 1/2]`. -/
theorem corr_b_monotone_on_half {l h : EuclideanSpace ℝ (Fin d) → ℝ}
    {Kl Kh cNorm : ℝ} (hKl : 0 ≤ Kl) (hKh : 0 ≤ Kh) (hcNorm : 0 ≤ cNorm)
    (hl_lip : ∀ x y, |l x - l y| ≤ Kl * ‖x - y‖)
    (hh_lip : ∀ x y, |h x - h y| ≤ Kh * ‖x - y‖)
    (hl_conv : ConvexOn ℝ Set.univ l) (hh_conv : ConvexOn ℝ Set.univ h)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (U E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d))
    {γ : Fin d → ℝ} (hγ : ∀ i, 0 ≤ γ i ∧ γ i ≤ 1) :
    let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun w => U.symm (gaussMollifyGrad l ε (U w))
    let G : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun v => WithLp.toLp 2 fun i => cNorm * γ i * (E.symm (gaussMollifyGrad h ε (E v)) i)
    let b : ℝ → ℝ := fun r =>
      ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d) ∂stdGauss d
    ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2), b 0 ≤ b r := by
  intro F G b
  cases d with
  | zero =>
      intro r _
      have h0 : ∀ s, b s = 0 := fun s => by
        dsimp [b]; simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
      rw [h0 0, h0 r]
  | succ m =>
      -- Dimension `m + 1`: work in Lebesgue coordinates `(w, v) ∈ (Fin (m+1) → ℝ) × (Fin (m+1) → ℝ)`!
      let D := m + 1
      have hl_poly := hasPolyGrowth_of_lipschitz hKl hl_lip
      have hh_poly := hasPolyGrowth_of_lipschitz hKh hh_lip
      have hF_cont : Continuous F := U.symm.continuous.comp ((continuous_gaussMollifyGrad hl_poly hε0 hε1).comp U.continuous)
      have hG_cont : Continuous G :=
        (PiLp.continuous_toLp 2 (fun _ : Fin D => ℝ)).comp (continuous_pi fun i =>
          continuous_const.mul ((EuclideanSpace.proj i).continuous.comp
            (E.symm.continuous.comp ((continuous_gaussMollifyGrad hh_poly hε0 hε1).comp E.continuous))))
      have hF_bd : ∀ w, ‖F w‖ ≤ Kl := fun w => by
        dsimp [F]; rw [U.symm.norm_map]; exact norm_gaussMollifyGrad_le hKl hl_lip hε0 _
      have hG_bd : ∀ v, ‖G v‖ ≤ cNorm * Kh := fun v => by
        have hsq : ‖G v‖ ^ 2 ≤ (cNorm * Kh) ^ 2 := by
          rw [EuclideanSpace.norm_sq_eq]
          calc ∑ i : Fin D, ‖G v i‖ ^ 2
              = ∑ i : Fin D, (cNorm * γ i) ^ 2 * ‖(E.symm (gaussMollifyGrad h ε (E v))) i‖ ^ 2 :=
                Finset.sum_congr rfl fun i _ => by
                  dsimp [G]
                  rw [abs_mul, mul_pow, sq_abs]
            _ ≤ ∑ i : Fin D, cNorm ^ 2 * ‖(E.symm (gaussMollifyGrad h ε (E v))) i‖ ^ 2 :=
                Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (by
                  rw [mul_pow]
                  exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [(hγ i).1, (hγ i).2])) (sq_nonneg _)
            _ = cNorm ^ 2 * ‖E.symm (gaussMollifyGrad h ε (E v))‖ ^ 2 := by
                rw [← Finset.mul_sum, EuclideanSpace.norm_sq_eq]
            _ ≤ cNorm ^ 2 * Kh ^ 2 := mul_le_mul_of_nonneg_left (by
                rw [E.symm.norm_map]
                exact pow_le_pow_left₀ (norm_nonneg _) (norm_gaussMollifyGrad_le hKh hh_lip hε0 _) 2)
                (sq_nonneg _)
            _ = (cNorm * Kh) ^ 2 := by ring
        nlinarith [norm_nonneg (G v), mul_nonneg hcNorm hKh]
      let Φ : (Fin D → ℝ) × (Fin D → ℝ) → ℝ := fun p =>
        inner ℝ (F (WithLp.toLp 2 p.1)) (G (WithLp.toLp 2 p.2))
      have hΦ_cont : Continuous Φ :=
        (hF_cont.comp ((PiLp.continuous_toLp 2 _).comp continuous_fst)).inner
          (hG_cont.comp ((PiLp.continuous_toLp 2 _).comp continuous_snd))
      have hΦ_bd : ∀ p, |Φ p| ≤ Kl * (cNorm * Kh) := fun p =>
        calc |Φ p| ≤ ‖F (WithLp.toLp 2 p.1)‖ * ‖G (WithLp.toLp 2 p.2)‖ := abs_real_inner_le_norm _ _
          _ ≤ Kl * (cNorm * Kh) := mul_le_mul (hF_bd _) (hG_bd _) (norm_nonneg _) hKl
      let pDens : ℝ → (Fin D → ℝ) × (Fin D → ℝ) → ℝ := fun r p =>
        ∏ j : Fin D, bivGaussDensity (r * γ j) (p.1 j) (p.2 j)
      let pDeriv : ℝ → (Fin D → ℝ) × (Fin D → ℝ) → ℝ := fun r p =>
        ∑ k : Fin D, γ k * bivGaussDensityDerivRho (r * γ k) (p.1 k) (p.2 k) *
          ∏ j ∈ Finset.univ.erase k, bivGaussDensity (r * γ j) (p.1 j) (p.2 j)
      let bLeb : ℝ → ℝ := fun r =>
        ∫ p : (Fin D → ℝ) × (Fin D → ℝ), pDens r p * Φ p ∂(volume.prod volume)
      have h_env_int : Integrable (fun x : ℝ => (1 + x ^ 2) * Real.exp (-x ^ 2 / 8)) volume :=
        integrable_one_add_sq_exp_neg_div_eight
      have hdom_int : Integrable (fun p : (Fin D → ℝ) × (Fin D → ℝ) =>
          (32 * (D : ℝ) * (Kl * (cNorm * Kh))) *
            ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
              (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)))) (volume.prod volume) := by
        have hpi : Integrable (fun x : Fin D → ℝ => ∏ j : Fin D, (1 + x j ^ 2) * Real.exp (-x j ^ 2 / 8)) volume :=
          Integrable.fintype_prod (f := fun (_ : Fin D) (t : ℝ) => (1 + t ^ 2) * Real.exp (-t ^ 2 / 8)) fun _ => h_env_int
        exact (hpi.mul_prod hpi).const_mul _
      have hb_eq_bLeb : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2), b r = bLeb r := fun r hr => by
        have hrγ : ∀ j : Fin D, |r * γ j| < 1 := fun j => by
          rw [abs_mul, abs_of_nonneg hr.1, abs_of_nonneg (hγ j).1]
          nlinarith [hr.2, (hγ j).1, (hγ j).2]
        have h1 := corrGauss_integral_eq_prod_bivDensity (d := D) hrγ
          (Φ := fun w v => inner ℝ (F w) (G v))
          ((hF_cont.comp continuous_fst).inner (hG_cont.comp continuous_snd))
          (mul_nonneg hKl (mul_nonneg hcNorm hKh))
          (fun w v => le_trans (abs_real_inner_le_norm _ _) (mul_le_mul (hF_bd w) (hG_bd v) (norm_nonneg _) hKl))
        dsimp only [b]; rw [h1]
        have hjoint : Integrable (fun p : (Fin D → ℝ) × (Fin D → ℝ) => pDens r p * Φ p) (volume.prod volume) := by
          have hrγ34 : ∀ j : Fin D, |r * γ j| ≤ 3 / 4 := fun j => by
            rw [abs_mul, abs_of_nonneg hr.1, abs_of_nonneg (hγ j).1]; nlinarith [hr.1, hr.2, (hγ j).1, (hγ j).2]
          refine Integrable.mono' hdom_int
            (((continuous_finsetProd Finset.univ fun j _ => by
                unfold bivGaussDensity; fun_prop).mul hΦ_cont).aestronglyMeasurable)
            (Filter.Eventually.of_forall fun p => ?_)
          rw [Real.norm_eq_abs, abs_mul]
          have hpd : |pDens r p| ≤ (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
              (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) := by
            dsimp [pDens]
            rw [abs_of_nonneg (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _),
              ← Finset.prod_mul_distrib]
            refine finset_prod_le_prod_nonneg (fun j _ => bivGaussDensity_nonneg _ _ _) fun j _ => ?_
            have hle := (bivGaussDensity_envelope (hrγ34 j) (p.1 j) (p.2 j)).1
            have h1x : Real.exp (-p.1 j ^ 2 / 8) ≤ (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8) := by
              nlinarith [sq_nonneg (p.1 j), Real.exp_pos (-p.1 j ^ 2 / 8)]
            have h1y : Real.exp (-p.2 j ^ 2 / 8) ≤ (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8) := by
              nlinarith [sq_nonneg (p.2 j), Real.exp_pos (-p.2 j ^ 2 / 8)]
            exact le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity))
          have hD1 : (1 : ℝ) ≤ 32 * (D : ℝ) := by
            have : (1 : ℝ) ≤ (D : ℝ) := by dsimp [D]; exact_mod_cast Nat.succ_pos m
            linarith
          have hmul := mul_le_mul hpd (hΦ_bd p) (abs_nonneg _) (by positivity)
          have hnn : 0 ≤ (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
              (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) * (Kl * (cNorm * Kh)) := by positivity
          nlinarith
        exact (MeasureTheory.integral_prod (fun p : (Fin D → ℝ) × (Fin D → ℝ) => pDens r p * Φ p) hjoint).symm
      -- Differentiate `bLeb` on `[-1/4, 3/4]` via `hasDerivAt_integral_of_dominated_loc_of_deriv_le`!
      have hbLeb_deriv : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
          HasDerivAt bLeb (∫ p : (Fin D → ℝ) × (Fin D → ℝ), pDeriv r p * Φ p ∂(volume.prod volume)) r := by
        intro r hr
        have hball_mem : Set.Icc (-1 / 4 : ℝ) (3 / 4) ∈ nhds r :=
          Icc_mem_nhds (by linarith [hr.1]) (by linarith [hr.2])
        have hs_in : ∀ s ∈ Set.Icc (-1 / 4 : ℝ) (3 / 4), ∀ j : Fin D, |s * γ j| ≤ 3 / 4 := fun s hs j => by
          rw [abs_mul, abs_of_nonneg (hγ j).1]
          have hs_abs : |s| ≤ 3 / 4 := abs_le.mpr ⟨by linarith [hs.1], hs.2⟩
          nlinarith [(hγ j).1, (hγ j).2, abs_nonneg s]
        have hder_pt : ∀ p (s : ℝ), s ∈ Set.Icc (-1 / 4 : ℝ) (3 / 4) →
            HasDerivAt (fun t => pDens t p * Φ p) (pDeriv s p * Φ p) s := fun p s hs => by
          have hprod_der : HasDerivAt (fun t => ∏ j : Fin D, bivGaussDensity (t * γ j) (p.1 j) (p.2 j))
              (∑ k : Fin D, (∏ j ∈ Finset.univ.erase k, bivGaussDensity (s * γ j) (p.1 j) (p.2 j)) *
                (bivGaussDensityDerivRho (s * γ k) (p.1 k) (p.2 k) * γ k)) s := by
            have h := HasDerivAt.finsetProd (u := Finset.univ)
              (f := fun j t => bivGaussDensity (t * γ j) (p.1 j) (p.2 j))
              (f' := fun j => bivGaussDensityDerivRho (s * γ j) (p.1 j) (p.2 j) * γ j)
              (x := s) fun k _ => by
                have hlin : HasDerivAt (fun t : ℝ => t * γ k) (γ k) s := by
                  simpa using (hasDerivAt_id s).mul_const (γ k)
                have hlt : |s * γ k| < 1 := lt_of_le_of_lt (hs_in s hs k) (by norm_num)
                exact (bivGaussDensity_hasDerivAt_rho hlt (p.1 k) (p.2 k)).comp s hlin
            have hfun_eq : (∏ i : Fin D, fun t : ℝ => bivGaussDensity (t * γ i) (p.1 i) (p.2 i)) =
                fun t => ∏ j : Fin D, bivGaussDensity (t * γ j) (p.1 j) (p.2 j) :=
              funext fun t => Finset.prod_apply t Finset.univ _
            rw [hfun_eq] at h
            simpa only [smul_eq_mul] using h
          have h1 := hprod_der.mul_const (Φ p)
          refine h1.congr_deriv ?_
          dsimp [pDeriv]; rw [Finset.sum_mul, Finset.sum_mul]
          refine Finset.sum_congr rfl fun k _ => by ring
        have hbd_der : ∀ p (s : ℝ), s ∈ Set.Icc (-1 / 4 : ℝ) (3 / 4) →
            ‖pDeriv s p * Φ p‖ ≤ (32 * (D : ℝ) * (Kl * (cNorm * Kh))) *
              ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := fun p s hs => by
          rw [Real.norm_eq_abs, abs_mul]
          have hp_bd : |pDeriv s p| ≤ 32 * (D : ℝ) *
              ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
            dsimp [pDeriv]
            calc |∑ k : Fin D, γ k * bivGaussDensityDerivRho (s * γ k) (p.1 k) (p.2 k) *
                    ∏ j ∈ Finset.univ.erase k, bivGaussDensity (s * γ j) (p.1 j) (p.2 j)|
                ≤ ∑ k : Fin D, |γ k * bivGaussDensityDerivRho (s * γ k) (p.1 k) (p.2 k) *
                    ∏ j ∈ Finset.univ.erase k, bivGaussDensity (s * γ j) (p.1 j) (p.2 j)| :=
                  Finset.abs_sum_le_sum_abs _ _
              _ ≤ ∑ _k : Fin D, 32 *
                    ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                      (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
                  refine Finset.sum_le_sum fun k _ => ?_
                  rw [abs_mul, abs_mul, abs_of_nonneg (hγ k).1,
                    abs_of_nonneg (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _)]
                  have hk_bd := (bivGaussDensity_envelope (hs_in s hs k) (p.1 k) (p.2 k)).2.2
                  have hrest_bd : ∏ j ∈ Finset.univ.erase k, bivGaussDensity (s * γ j) (p.1 j) (p.2 j) ≤
                      ∏ j ∈ Finset.univ.erase k,
                        (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                          ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
                    refine finset_prod_le_prod_nonneg (fun j _ => bivGaussDensity_nonneg _ _ _) fun j _ => ?_
                    have hle := (bivGaussDensity_envelope (hs_in s hs j) (p.1 j) (p.2 j)).1
                    have h1x : Real.exp (-p.1 j ^ 2 / 8) ≤ (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8) := by
                      nlinarith [sq_nonneg (p.1 j), Real.exp_pos (-p.1 j ^ 2 / 8)]
                    have h1y : Real.exp (-p.2 j ^ 2 / 8) ≤ (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8) := by
                      nlinarith [sq_nonneg (p.2 j), Real.exp_pos (-p.2 j ^ 2 / 8)]
                    exact le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity))
                  have hsplit : (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                      (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) =
                      (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                        ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) *
                      ∏ j ∈ Finset.univ.erase k,
                        (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                          ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
                    rw [← Finset.prod_mul_distrib, ← Finset.mul_prod_erase _ _ (Finset.mem_univ k)]
                  rw [hsplit]
                  have h1 : γ k * |bivGaussDensityDerivRho (s * γ k) (p.1 k) (p.2 k)| ≤
                      32 * (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                        ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) := by
                    calc _ ≤ 1 * (32 * (1 + p.1 k ^ 2) * (1 + p.2 k ^ 2) *
                            (Real.exp (-p.1 k ^ 2 / 8) * Real.exp (-p.2 k ^ 2 / 8))) :=
                          mul_le_mul (hγ k).2 hk_bd (abs_nonneg _) zero_le_one
                      _ = 32 * (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                            ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) := by ring
                  calc _ ≤ (32 * (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                            ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8)))) *
                          ∏ j ∈ Finset.univ.erase k,
                            (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                              ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) :=
                        mul_le_mul h1 hrest_bd (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _) (by positivity)
                    _ = _ := by ring
              _ = 32 * (D : ℝ) * ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                    (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
                  simp [Finset.sum_const, nsmul_eq_mul]; ring
          calc |pDeriv s p| * |Φ p|
              ≤ (32 * (D : ℝ) * ((∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                  (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)))) * (Kl * (cNorm * Kh)) :=
                mul_le_mul hp_bd (hΦ_bd p) (abs_nonneg _) (by positivity)
            _ = _ := by ring
        have hint_r : Integrable (fun p : (Fin D → ℝ) × (Fin D → ℝ) => pDens r p * Φ p) (volume.prod volume) := by
          refine Integrable.mono' hdom_int
            (((continuous_finsetProd Finset.univ fun j _ => by unfold bivGaussDensity; fun_prop).mul hΦ_cont).aestronglyMeasurable)
            (Filter.Eventually.of_forall fun p => ?_)
          rw [Real.norm_eq_abs, abs_mul]
          have hpd : |pDens r p| ≤ (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
              (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) := by
            dsimp [pDens]
            rw [abs_of_nonneg (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _), ← Finset.prod_mul_distrib]
            refine finset_prod_le_prod_nonneg (fun j _ => bivGaussDensity_nonneg _ _ _) fun j _ => ?_
            have hle := (bivGaussDensity_envelope (hs_in r ⟨by linarith [hr.1], by linarith [hr.2]⟩ j) (p.1 j) (p.2 j)).1
            have h1x : Real.exp (-p.1 j ^ 2 / 8) ≤ (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8) := by
              nlinarith [sq_nonneg (p.1 j), Real.exp_pos (-p.1 j ^ 2 / 8)]
            have h1y : Real.exp (-p.2 j ^ 2 / 8) ≤ (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8) := by
              nlinarith [sq_nonneg (p.2 j), Real.exp_pos (-p.2 j ^ 2 / 8)]
            exact le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity))
          have hD1 : (1 : ℝ) ≤ 32 * (D : ℝ) := by
            have : (1 : ℝ) ≤ (D : ℝ) := by dsimp [D]; exact_mod_cast Nat.succ_pos m
            linarith
          have hmul := mul_le_mul hpd (hΦ_bd p) (abs_nonneg _) (by positivity)
          have hnn : 0 ≤ (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
              (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) * (Kl * (cNorm * Kh)) := by positivity
          nlinarith
        have hres := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.prod volume)
          (F := fun s p => pDens s p * Φ p) (F' := fun s p => pDeriv s p * Φ p)
          (s := Set.Icc (-1 / 4 : ℝ) (3 / 4)) hball_mem
          (Filter.Eventually.of_forall fun s =>
            ((continuous_finsetProd Finset.univ fun j _ => by unfold bivGaussDensity; fun_prop).mul hΦ_cont).aestronglyMeasurable)
          hint_r
          ((continuous_finsetSum Finset.univ fun k _ =>
            (continuous_const.mul (by unfold bivGaussDensityDerivRho bivGaussDensity; fun_prop)).mul
              (continuous_finsetProd _ fun j _ => by unfold bivGaussDensity; fun_prop)).mul hΦ_cont).aestronglyMeasurable
          (Filter.Eventually.of_forall fun p s hs => hbd_der p s hs)
          hdom_int
          (Filter.Eventually.of_forall fun p s hs => hder_pt p s hs)
        exact hres.2
      -- Prove the derivative `∫ p, pDeriv r p * Φ p ≥ 0` via coordinatewise `bivGaussDensity_deriv_ibp` + PSD trace!
      have hbLeb_deriv_nn : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
          0 ≤ ∫ p : (Fin D → ℝ) × (Fin D → ℝ), pDeriv r p * Φ p ∂(volume.prod volume) := by
        intro r hr
        have hrγ34 : ∀ j : Fin D, |r * γ j| ≤ 3 / 4 := fun j => by
          rw [abs_mul, abs_of_nonneg hr.1, abs_of_nonneg (hγ j).1]; nlinarith [hr.1, hr.2, (hγ j).1, (hγ j).2]
        let Hl : (Fin D → ℝ) → Matrix (Fin D) (Fin D) ℝ := fun w =>
          Matrix.of fun i k =>
            (ε⁻¹) ^ 2 * gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • U (WithLp.toLp 2 w))
              (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1))
        let Hh : (Fin D → ℝ) → Matrix (Fin D) (Fin D) ℝ := fun v =>
          Matrix.of fun i k =>
            (ε⁻¹) ^ 2 * gaussHessBilin (fun y => h (ε • y)) (ε⁻¹ • E (WithLp.toLp 2 v))
              (E (EuclideanSpace.single i 1)) (E (EuclideanSpace.single k 1))
        have hHl_bd : ∀ w i k, |Hl w i k| ≤ Kl / ε := fun w i k => by
          dsimp [Hl, Matrix.of_apply]
          rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
          have hlip_s : ∀ a b, |l (ε • a) - l (ε • b)| ≤ (Kl * ε) * ‖a - b‖ := fun a b => by
            calc _ ≤ Kl * ‖ε • a - ε • b‖ := hl_lip _ _
              _ = Kl * (ε * ‖a - b‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hε0]
              _ = (Kl * ε) * ‖a - b‖ := by ring
          have h1 := abs_gaussHessBilin_le_of_lipschitz (mul_nonneg hKl hε0.le) hlip_s
            (ε⁻¹ • U (WithLp.toLp 2 w)) (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1))
          rw [U.norm_map, U.norm_map, norm_euclideanSingle_one, norm_euclideanSingle_one, mul_one, mul_one] at h1
          calc (ε⁻¹) ^ 2 * |gaussHessBilin (fun y => l (ε • y)) (ε⁻¹ • U (WithLp.toLp 2 w))
                  (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1))|
              ≤ (ε⁻¹) ^ 2 * (Kl * ε) := mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
            _ = Kl / ε := by field_simp [hε0.ne']
        have hHh_bd : ∀ v i k, |Hh v i k| ≤ Kh / ε := fun v i k => by
          dsimp [Hh, Matrix.of_apply]
          rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
          have hlip_s : ∀ a b, |h (ε • a) - h (ε • b)| ≤ (Kh * ε) * ‖a - b‖ := fun a b => by
            calc _ ≤ Kh * ‖ε • a - ε • b‖ := hh_lip _ _
              _ = Kh * (ε * ‖a - b‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hε0]
              _ = (Kh * ε) * ‖a - b‖ := by ring
          have h1 := abs_gaussHessBilin_le_of_lipschitz (mul_nonneg hKh hε0.le) hlip_s
            (ε⁻¹ • E (WithLp.toLp 2 v)) (E (EuclideanSpace.single i 1)) (E (EuclideanSpace.single k 1))
          rw [E.norm_map, E.norm_map, norm_euclideanSingle_one, norm_euclideanSingle_one, mul_one, mul_one] at h1
          calc (ε⁻¹) ^ 2 * |gaussHessBilin (fun y => h (ε • y)) (ε⁻¹ • E (WithLp.toLp 2 v))
                  (E (EuclideanSpace.single i 1)) (E (EuclideanSpace.single k 1))|
              ≤ (ε⁻¹) ^ 2 * (Kh * ε) := mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
            _ = Kh / ε := by field_simp [hε0.ne']
        -- Expand `∫ p, pDeriv r p * Φ p = ∑ k, ∑ i, γ k * (cNorm * γ i) * ∫ p, pDens r p * Hl p.1 i k * Hh p.2 i k`!
        let term : Fin D → Fin D → (Fin D → ℝ) × (Fin D → ℝ) → ℝ := fun k i p =>
          γ k * bivGaussDensityDerivRho (r * γ k) (p.1 k) (p.2 k) *
            (∏ j ∈ Finset.univ.erase k, bivGaussDensity (r * γ j) (p.1 j) (p.2 j)) *
            (F (WithLp.toLp 2 p.1) i * G (WithLp.toLp 2 p.2) i)
        let termPost : Fin D → Fin D → (Fin D → ℝ) × (Fin D → ℝ) → ℝ := fun k i p =>
          cNorm * γ i * γ k * pDens r p * Hl p.1 i k * Hh p.2 i k
        have hterm_int : ∀ k i, Integrable (term k i) (volume.prod volume) := fun k i => by
          refine Integrable.mono' hdom_int ?_ (Filter.Eventually.of_forall fun p => ?_)
          · exact ((((continuous_const.mul (by unfold bivGaussDensityDerivRho bivGaussDensity; fun_prop)).mul
              (continuous_finsetProd _ fun j _ => by unfold bivGaussDensity; fun_prop)).mul
              (((EuclideanSpace.proj i).continuous.comp (hF_cont.comp ((PiLp.continuous_toLp 2 _).comp continuous_fst))).mul
                ((EuclideanSpace.proj i).continuous.comp (hG_cont.comp ((PiLp.continuous_toLp 2 _).comp continuous_snd)))))).aestronglyMeasurable
          · rw [Real.norm_eq_abs]; dsimp [term]
            rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg (hγ k).1,
              abs_of_nonneg (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _)]
            have hk_bd := (bivGaussDensity_envelope (hrγ34 k) (p.1 k) (p.2 k)).2.2
            have hFi : |F (WithLp.toLp 2 p.1) i| ≤ Kl :=
              le_trans (by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (F (WithLp.toLp 2 p.1)) i) (hF_bd _)
            have hGi : |G (WithLp.toLp 2 p.2) i| ≤ cNorm * Kh :=
              le_trans (by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (G (WithLp.toLp 2 p.2)) i) (hG_bd _)
            have hrest_bd : ∏ j ∈ Finset.univ.erase k, bivGaussDensity (r * γ j) (p.1 j) (p.2 j) ≤
                ∏ j ∈ Finset.univ.erase k,
                  (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                    ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
              refine finset_prod_le_prod_nonneg (fun j _ => bivGaussDensity_nonneg _ _ _) fun j _ => ?_
              have hle := (bivGaussDensity_envelope (hrγ34 j) (p.1 j) (p.2 j)).1
              have h1x : Real.exp (-p.1 j ^ 2 / 8) ≤ (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8) := by
                nlinarith [sq_nonneg (p.1 j), Real.exp_pos (-p.1 j ^ 2 / 8)]
              have h1y : Real.exp (-p.2 j ^ 2 / 8) ≤ (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8) := by
                nlinarith [sq_nonneg (p.2 j), Real.exp_pos (-p.2 j ^ 2 / 8)]
              exact le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity))
            have hsplit : (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) =
                (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                  ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) *
                ∏ j ∈ Finset.univ.erase k,
                  (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                    ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8))) := by
              rw [← Finset.prod_mul_distrib, ← Finset.mul_prod_erase _ _ (Finset.mem_univ k)]
            have hD1 : (1 : ℝ) ≤ (D : ℝ) := by dsimp [D]; exact_mod_cast Nat.succ_pos m
            have h1 : γ k * |bivGaussDensityDerivRho (r * γ k) (p.1 k) (p.2 k)| ≤
                32 * (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                  ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) := by
              calc _ ≤ 1 * (32 * (1 + p.1 k ^ 2) * (1 + p.2 k ^ 2) *
                      (Real.exp (-p.1 k ^ 2 / 8) * Real.exp (-p.2 k ^ 2 / 8))) :=
                    mul_le_mul (hγ k).2 hk_bd (abs_nonneg _) zero_le_one
                _ = 32 * (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                      ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) := by ring
            have h2 := mul_le_mul (mul_le_mul h1 hrest_bd (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _) (by positivity))
              (mul_le_mul hFi hGi (abs_nonneg _) hKl) (by positivity) (by positivity)
            rw [hsplit]
            have hnn : 0 ≤ (((1 + p.1 k ^ 2) * Real.exp (-p.1 k ^ 2 / 8)) *
                ((1 + p.2 k ^ 2) * Real.exp (-p.2 k ^ 2 / 8))) *
                (∏ j ∈ Finset.univ.erase k,
                  (((1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                    ((1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)))) * (Kl * (cNorm * Kh)) := by positivity
            nlinarith
        have htermPost_int : ∀ k i, Integrable (termPost k i) (volume.prod volume) := fun k i => by
          have hpi : Integrable (fun x : Fin D → ℝ => ∏ j : Fin D, (1 + x j ^ 2) * Real.exp (-x j ^ 2 / 8)) volume :=
            Integrable.fintype_prod (f := fun (_ : Fin D) (t : ℝ) => (1 + t ^ 2) * Real.exp (-t ^ 2 / 8)) fun _ => h_env_int
          refine Integrable.mono' ((hpi.mul_prod hpi).const_mul (cNorm * (Kl / ε) * (Kh / ε))) ?_
            (Filter.Eventually.of_forall fun p => ?_)
          · have hHl_c : Continuous (fun w : Fin D → ℝ => Hl w i k) :=
              (continuous_gaussMollifyHess hKl hl_lip hε0 hε1 _ _).comp (U.continuous.comp (PiLp.continuous_toLp 2 _))
            have hHh_c : Continuous (fun v : Fin D → ℝ => Hh v i k) :=
              (continuous_gaussMollifyHess hKh hh_lip hε0 hε1 _ _).comp (E.continuous.comp (PiLp.continuous_toLp 2 _))
            exact (((continuous_const.mul (continuous_finsetProd Finset.univ fun j _ => by
              unfold bivGaussDensity; fun_prop)).mul (hHl_c.comp continuous_fst)).mul (hHh_c.comp continuous_snd)).aestronglyMeasurable
          · rw [Real.norm_eq_abs]; dsimp [termPost]
            rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg hcNorm,
              abs_of_nonneg (hγ i).1, abs_of_nonneg (hγ k).1,
              abs_of_nonneg (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _)]
            have hpd : pDens r p ≤ (∏ j : Fin D, (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8)) *
                (∏ j : Fin D, (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8)) := by
              dsimp [pDens]; rw [← Finset.prod_mul_distrib]
              refine finset_prod_le_prod_nonneg (fun j _ => bivGaussDensity_nonneg _ _ _) fun j _ => ?_
              have hle := (bivGaussDensity_envelope (hrγ34 j) (p.1 j) (p.2 j)).1
              have h1x : Real.exp (-p.1 j ^ 2 / 8) ≤ (1 + p.1 j ^ 2) * Real.exp (-p.1 j ^ 2 / 8) := by
                nlinarith [sq_nonneg (p.1 j), Real.exp_pos (-p.1 j ^ 2 / 8)]
              have h1y : Real.exp (-p.2 j ^ 2 / 8) ≤ (1 + p.2 j ^ 2) * Real.exp (-p.2 j ^ 2 / 8) := by
                nlinarith [sq_nonneg (p.2 j), Real.exp_pos (-p.2 j ^ 2 / 8)]
              exact le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity))
            have h1 : cNorm * γ i * γ k ≤ cNorm := by
              have hγik : γ i * γ k ≤ 1 := by nlinarith [(hγ i).1, (hγ i).2, (hγ k).1, (hγ k).2]
              nlinarith [hcNorm]
            have h2 := mul_le_mul (mul_le_mul h1 hpd (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _) hcNorm)
              (mul_le_mul (hHl_bd p.1 i k) (hHh_bd p.2 i k) (abs_nonneg _) (by positivity)) (by positivity) (by positivity)
            linarith
        -- Key coordinate-`k` IBP step: `∫ p, term k i p = ∫ p, termPost k i p`!
        have hibp_ki : ∀ k i : Fin D,
            ∫ p : (Fin D → ℝ) × (Fin D → ℝ), term k i p ∂(volume.prod volume) =
              ∫ p : (Fin D → ℝ) × (Fin D → ℝ), termPost k i p ∂(volume.prod volume) := fun k i => by
          let ek := MeasurableEquiv.piFinSuccAbove (fun _ : Fin D => ℝ) k
          have hmp_ek : MeasurePreserving ek (volume : Measure (Fin D → ℝ))
              ((volume : Measure ℝ).prod (volume : Measure (Fin m → ℝ))) :=
            MeasureTheory.volume_preserving_piFinSuccAbove (fun _ : Fin D => ℝ) k
          let ePair : ((Fin D → ℝ) × (Fin D → ℝ)) ≃ᵐ
              ((ℝ × ℝ) × ((Fin m → ℝ) × (Fin m → ℝ))) :=
            (ek.prodCongr ek).trans (prod4Equiv ℝ (Fin m → ℝ) ℝ (Fin m → ℝ))
          have hmp_pair : MeasurePreserving ePair (volume.prod volume)
              ((volume.prod volume).prod (volume.prod volume)) :=
            (hmp_ek.prod hmp_ek).trans (measurePreserving_prod4 volume volume volume volume)
          rw [← hmp_pair.symm.integral_comp ePair.symm.measurableEmbedding,
            ← hmp_pair.symm.integral_comp ePair.symm.measurableEmbedding]
          have hint1_e : Integrable (fun q => term k i (ePair.symm q))
              ((volume.prod volume).prod (volume.prod volume)) :=
            (hmp_pair.symm.integrable_comp_emb ePair.symm.measurableEmbedding).mpr (hterm_int k i)
          have hint2_e : Integrable (fun q => termPost k i (ePair.symm q))
              ((volume.prod volume).prod (volume.prod volume)) :=
            (hmp_pair.symm.integrable_comp_emb ePair.symm.measurableEmbedding).mpr (htermPost_int k i)
          rw [MeasureTheory.integral_prod_symm _ hint1_e, MeasureTheory.integral_prod_symm _ hint2_e]
          refine integral_congr_ae (Filter.Eventually.of_forall fun yz => ?_)
          have hproj_k : ∀ (x : ℝ) (y : Fin m → ℝ), ek.symm (x, y) k = x := fun x y =>
            Fin.insertNth_apply_same (α := fun _ : Fin D => ℝ) k x y
          have hproj_rest : ∀ (x : ℝ) (y : Fin m → ℝ) (j : Fin m), ek.symm (x, y) (k.succAbove j) = y j :=
            fun x y j => Fin.insertNth_apply_succAbove (α := fun _ : Fin D => ℝ) k x y j
          let prodRest : ℝ := ∏ j : Fin m, bivGaussDensity (r * γ (k.succAbove j)) (yz.1 j) (yz.2 j)
          have herase_eq : ∀ (x₁ x₂ : ℝ),
              ∏ j ∈ Finset.univ.erase k, bivGaussDensity (r * γ j) (ek.symm (x₁, yz.1) j) (ek.symm (x₂, yz.2) j) =
                prodRest := fun x₁ x₂ => by
            dsimp [prodRest]
            have himg : Finset.univ.erase k = Finset.image k.succAbove Finset.univ := by
              ext j; simp
            rw [himg, Finset.prod_image (fun a _ b _ hab => Fin.succAbove_right_injective hab)]
            refine Finset.prod_congr rfl fun j _ => ?_
            rw [hproj_rest, hproj_rest]
          -- Pull out `γ k * cNorm * γ i * prodRest` and apply 1D `bivGaussDensity_deriv_ibp`!
          let φ : ℝ → ℝ := fun x => F (WithLp.toLp 2 (ek.symm (x, yz.1))) i
          let φ' : ℝ → ℝ := fun x => Hl (ek.symm (x, yz.1)) i k
          let ψ : ℝ → ℝ := fun x => E.symm (gaussMollifyGrad h ε (E (WithLp.toLp 2 (ek.symm (x, yz.2))))) i
          let ψ' : ℝ → ℝ := fun x => Hh (ek.symm (x, yz.2)) i k
          have hφ_der : ∀ x, HasDerivAt φ (φ' x) x := fun x => by
            let x0 : EuclideanSpace ℝ (Fin D) := U (WithLp.toLp 2 (ek.symm (0, yz.1)))
            have hrew : φ = fun s => inner ℝ (gaussMollifyGrad l ε (x0 + s • U (EuclideanSpace.single k 1)))
                (U (EuclideanSpace.single i 1)) := by
              funext s
              dsimp [φ, F]
              rw [show (U.symm (gaussMollifyGrad l ε (U (WithLp.toLp 2 (ek.symm (s, yz.1)))))).ofLp i =
                    inner ℝ (U.symm (gaussMollifyGrad l ε (U (WithLp.toLp 2 (ek.symm (s, yz.1))))))
                      (EuclideanSpace.single i 1) by simp [EuclideanSpace.inner_single_right],
                ← U.inner_map_map, U.apply_symm_apply]
              congr 2
              rw [← map_smul, ← map_add]
              congr 1; ext j
              by_cases hjk : j = k
              · subst hjk; simp [hproj_k]
              · obtain ⟨j', rfl⟩ := Fin.exists_succAbove_eq hjk
                simp [hproj_rest]
            rw [hrew]
            have h1 := hasDerivAt_gaussMollifyGrad_inner hKl hl_lip hε0 hε1 x0
              (U (EuclideanSpace.single i 1)) (U (EuclideanSpace.single k 1)) x
            have hpt_eq : x0 + x • U (EuclideanSpace.single k 1) = U (WithLp.toLp 2 (ek.symm (x, yz.1))) := by
              dsimp [x0]; rw [← map_smul, ← map_add]; congr 1; ext j
              by_cases hjk : j = k
              · subst hjk; simp [hproj_k]
              · obtain ⟨j', rfl⟩ := Fin.exists_succAbove_eq hjk
                simp [hproj_rest]
            rwa [hpt_eq] at h1
          have hψ_der : ∀ x, HasDerivAt ψ (ψ' x) x := fun x => by
            let y0 : EuclideanSpace ℝ (Fin D) := E (WithLp.toLp 2 (ek.symm (0, yz.2)))
            have hrew : ψ = fun s => inner ℝ (gaussMollifyGrad h ε (y0 + s • E (EuclideanSpace.single k 1)))
                (E (EuclideanSpace.single i 1)) := by
              funext s
              dsimp [ψ]
              rw [show (E.symm (gaussMollifyGrad h ε (E (WithLp.toLp 2 (ek.symm (s, yz.2)))))).ofLp i =
                    inner ℝ (E.symm (gaussMollifyGrad h ε (E (WithLp.toLp 2 (ek.symm (s, yz.2))))))
                      (EuclideanSpace.single i 1) by simp [EuclideanSpace.inner_single_right],
                ← E.inner_map_map, E.apply_symm_apply]
              congr 2
              rw [← map_smul, ← map_add]
              congr 1; ext j
              by_cases hjk : j = k
              · subst hjk; simp [hproj_k]
              · obtain ⟨j', rfl⟩ := Fin.exists_succAbove_eq hjk
                simp [hproj_rest]
            rw [hrew]
            have h1 := hasDerivAt_gaussMollifyGrad_inner hKh hh_lip hε0 hε1 y0
              (E (EuclideanSpace.single i 1)) (E (EuclideanSpace.single k 1)) x
            have hpt_eq : y0 + x • E (EuclideanSpace.single k 1) = E (WithLp.toLp 2 (ek.symm (x, yz.2))) := by
              dsimp [y0]; rw [← map_smul, ← map_add]; congr 1; ext j
              by_cases hjk : j = k
              · subst hjk; simp [hproj_k]
              · obtain ⟨j', rfl⟩ := Fin.exists_succAbove_eq hjk
                simp [hproj_rest]
            rwa [hpt_eq] at h1
          have hM_bd : ∀ t, |φ t| ≤ (Kl + Kh) / ε ∧ |φ' t| ≤ (Kl + Kh) / ε ∧
              |ψ t| ≤ (Kl + Kh) / ε ∧ |ψ' t| ≤ (Kl + Kh) / ε := fun t => by
            have h1 : |φ t| ≤ Kl :=
              le_trans (by simpa [Real.norm_eq_abs, φ] using PiLp.norm_apply_le (F (WithLp.toLp 2 (ek.symm (t, yz.1)))) i) (hF_bd _)
            have h2 : |ψ t| ≤ Kh := by
              have hb : ‖E.symm (gaussMollifyGrad h ε (E (WithLp.toLp 2 (ek.symm (t, yz.2)))))‖ ≤ Kh := by
                rw [E.symm.norm_map]; exact norm_gaussMollifyGrad_le hKh hh_lip hε0 _
              exact le_trans (by simpa [Real.norm_eq_abs, ψ] using PiLp.norm_apply_le (E.symm (gaussMollifyGrad h ε (E (WithLp.toLp 2 (ek.symm (t, yz.2)))))) i) hb
            have hKl_le : Kl ≤ (Kl + Kh) / ε := by
              rw [le_div_iff₀ hε0]; nlinarith
            have hKh_le : Kh ≤ (Kl + Kh) / ε := by
              rw [le_div_iff₀ hε0]; nlinarith
            refine ⟨le_trans h1 hKl_le, le_trans (hHl_bd _ i k) (div_le_div_of_nonneg_right (by linarith) hε0.le),
              le_trans h2 hKh_le, le_trans (hHh_bd _ i k) (div_le_div_of_nonneg_right (by linarith) hε0.le)⟩
          have hek_cont : ∀ y : Fin m → ℝ, Continuous (fun x : ℝ => ek.symm (x, y)) := fun y =>
            continuous_pi fun j => by
              by_cases hjk : j = k
              · subst hjk; simp_rw [hproj_k]; exact continuous_id
              · obtain ⟨j', rfl⟩ := Fin.exists_succAbove_eq hjk
                simpa [hproj_rest] using continuous_const
          have hφ'_cont : Continuous φ' :=
            (continuous_gaussMollifyHess hKl hl_lip hε0 hε1 _ _).comp
              (U.continuous.comp ((PiLp.continuous_toLp 2 _).comp (hek_cont yz.1)))
          have hψ'_cont : Continuous ψ' :=
            (continuous_gaussMollifyHess hKh hh_lip hε0 hε1 _ _).comp
              (E.continuous.comp ((PiLp.continuous_toLp 2 _).comp (hek_cont yz.2)))
          have hibp1 := bivGaussDensity_deriv_ibp (hrγ34 k) (by positivity : 0 ≤ (Kl + Kh) / ε)
            hφ_der hψ_der hφ'_cont hψ'_cont hM_bd
          -- Rewrite both sides of the inner `(ℝ × ℝ)` integral to match `hibp1`!
          have hePair_symm : ∀ q : ℝ × ℝ,
              ePair.symm (q, yz) = (ek.symm (q.1, yz.1), ek.symm (q.2, yz.2)) := fun q => rfl
          have hlhs_eq : ∀ q : ℝ × ℝ,
              term k i (ePair.symm (q, yz)) =
                (cNorm * γ i * γ k * prodRest) * (bivGaussDensityDerivRho (r * γ k) q.1 q.2 * φ q.1 * ψ q.2) := fun q => by
            rw [hePair_symm]
            dsimp [term, φ, ψ, G]
            rw [hproj_k, hproj_k, herase_eq q.1 q.2]
            ring
          have hrhs_eq : ∀ q : ℝ × ℝ,
              termPost k i (ePair.symm (q, yz)) =
                (cNorm * γ i * γ k * prodRest) * (bivGaussDensity (r * γ k) q.1 q.2 * φ' q.1 * ψ' q.2) := fun q => by
            rw [hePair_symm]
            dsimp [termPost, pDens, φ', ψ']
            rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k), hproj_k, hproj_k, herase_eq q.1 q.2]
            ring
          simp_rw [hlhs_eq, hrhs_eq, integral_const_mul]
          congr 1
          have hj1 : Integrable (fun q : ℝ × ℝ => bivGaussDensityDerivRho (r * γ k) q.1 q.2 * φ q.1 * ψ q.2)
              (volume.prod volume) := by
            have hcd : Continuous (fun q : ℝ × ℝ => bivGaussDensityDerivRho (r * γ k) q.1 q.2) := by
              unfold bivGaussDensityDerivRho bivGaussDensity; fun_prop
            refine Integrable.mono' ((h_env_int.mul_prod h_env_int).const_mul (32 * ((Kl + Kh) / ε) * ((Kl + Kh) / ε)))
              ((hcd.mul ((continuous_iff_continuousAt.mpr fun t => (hφ_der t).continuousAt).comp continuous_fst)).mul
                ((continuous_iff_continuousAt.mpr fun t => (hψ_der t).continuousAt).comp continuous_snd)).aestronglyMeasurable
              (Filter.Eventually.of_forall fun q => ?_)
            rw [Real.norm_eq_abs, abs_mul, abs_mul]
            have h1 := mul_le_mul (mul_le_mul (bivGaussDensity_envelope (hrγ34 k) q.1 q.2).2.2 (hM_bd q.1).1 (abs_nonneg _) (by positivity))
              (hM_bd q.2).2.2.1 (abs_nonneg _) (by positivity)
            linarith
          have hj2 : Integrable (fun q : ℝ × ℝ => bivGaussDensity (r * γ k) q.1 q.2 * φ' q.1 * ψ' q.2)
              (volume.prod volume) := by
            have hcd : Continuous (fun q : ℝ × ℝ => bivGaussDensity (r * γ k) q.1 q.2) := by
              unfold bivGaussDensity; fun_prop
            refine Integrable.mono' ((h_env_int.mul_prod h_env_int).const_mul (((Kl + Kh) / ε) * ((Kl + Kh) / ε)))
              ((hcd.mul (hφ'_cont.comp continuous_fst)).mul (hψ'_cont.comp continuous_snd)).aestronglyMeasurable
              (Filter.Eventually.of_forall fun q => ?_)
            rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg (bivGaussDensity_nonneg _ _ _)]
            have hle := (bivGaussDensity_envelope (hrγ34 k) q.1 q.2).1
            have h1x : Real.exp (-q.1 ^ 2 / 8) ≤ (1 + q.1 ^ 2) * Real.exp (-q.1 ^ 2 / 8) := by
              nlinarith [sq_nonneg q.1, Real.exp_pos (-q.1 ^ 2 / 8)]
            have h1y : Real.exp (-q.2 ^ 2 / 8) ≤ (1 + q.2 ^ 2) * Real.exp (-q.2 ^ 2 / 8) := by
              nlinarith [sq_nonneg q.2, Real.exp_pos (-q.2 ^ 2 / 8)]
            have h1 := mul_le_mul (mul_le_mul (le_trans hle (mul_le_mul h1x h1y (Real.exp_pos _).le (by positivity)))
              (hM_bd q.1).2.1 (abs_nonneg _) (by positivity)) (hM_bd q.2).2.2.2 (abs_nonneg _) (by positivity)
            linarith
          rw [MeasureTheory.integral_prod _ hj1, MeasureTheory.integral_prod _ hj2]
          exact hibp1
        -- Rewrite `∫ p, pDeriv r p * Φ p = ∫ p, ∑ k, ∑ i, termPost k i p` and prove integrand ≥ 0!
        have hdecomp : (fun p : (Fin D → ℝ) × (Fin D → ℝ) => pDeriv r p * Φ p) =
            fun p => ∑ k : Fin D, ∑ i : Fin D, term k i p := by
          funext p
          dsimp [pDeriv, Φ, term]
          rw [EuclideanSpace.inner_eq_star_dotProduct]
          simp only [dotProduct, star_trivial]
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [hdecomp, integral_finsetSum Finset.univ (fun k _ => integrable_finsetSum Finset.univ fun i _ => hterm_int k i)]
        have hsum_eq : ∑ k : Fin D, ∫ p, (∑ i : Fin D, term k i p) ∂(volume.prod volume) =
            ∫ p : (Fin D → ℝ) × (Fin D → ℝ), (∑ k : Fin D, ∑ i : Fin D, termPost k i p) ∂(volume.prod volume) := by
          have h1 : ∀ k : Fin D, ∫ p, (∑ i : Fin D, term k i p) ∂(volume.prod volume) =
              ∑ i : Fin D, ∫ p, termPost k i p ∂(volume.prod volume) := fun k => by
            rw [integral_finsetSum Finset.univ (fun i _ => hterm_int k i)]
            exact Finset.sum_congr rfl fun i _ => hibp_ki k i
          simp_rw [h1]
          rw [integral_finsetSum Finset.univ (fun k _ => integrable_finsetSum Finset.univ fun i _ => htermPost_int k i)]
          exact Finset.sum_congr rfl fun k _ => (integral_finsetSum Finset.univ fun i _ => htermPost_int k i).symm
        rw [hsum_eq]
        refine integral_nonneg_of_ae (Filter.Eventually.of_forall fun p => ?_)
        dsimp only [Pi.zero_apply, termPost]
        -- Factor out `cNorm * pDens r p ≥ 0` and identify `(D_γ * Hl p.1 * D_γ * Hh p.2).trace ≥ 0`!
        let Dγ : Matrix (Fin D) (Fin D) ℝ := Matrix.diagonal γ
        have hHl_psd : (Hl p.1).PosSemidef :=
          mollifyHessMat_posSemidef hl_poly hl_conv hε0 hε1 U (WithLp.toLp 2 p.1)
        have hHh_psd : (Hh p.2).PosSemidef :=
          mollifyHessMat_posSemidef hh_poly hh_conv hε0 hε1 E (WithLp.toLp 2 p.2)
        have hD_T : Dγᵀ = Dγ := Matrix.diagonal_transpose γ
        have hconj_psd : (Dγ * Hl p.1 * Dγ).PosSemidef := by
          simpa [hD_T] using hHl_psd.conjTranspose_mul_mul_same Dγ
        have htr_nn : 0 ≤ (Dγ * Hl p.1 * Dγ * Hh p.2).trace :=
          trace_mul_nonneg_of_posSemidef hconj_psd hHh_psd
        have htr_eq : ∑ k : Fin D, ∑ i : Fin D, cNorm * γ i * γ k * pDens r p * Hl p.1 i k * Hh p.2 i k =
            cNorm * pDens r p * (Dγ * Hl p.1 * Dγ * Hh p.2).trace := by
          rw [Matrix.trace, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          simp only [Matrix.diag_apply, Matrix.mul_apply, Dγ, Matrix.diagonal]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          have hsymm_l : Hl p.1 k i = Hl p.1 i k := by
            have := congrFun (congrFun hHl_psd.1 i) k
            simpa [Matrix.conjTranspose_apply, star_trivial] using this
          simp [hsymm_l]; ring
        rw [htr_eq]
        exact mul_nonneg (mul_nonneg hcNorm (Finset.prod_nonneg fun j _ => bivGaussDensity_nonneg _ _ _)) htr_nn
      -- Conclude monotonicity of `bLeb` on `[0, 1/2]`, hence `b 0 ≤ b r`!
      have hmono : MonotoneOn bLeb (Set.Icc (0 : ℝ) (1 / 2)) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) (1 / 2)) ?_ ?_ ?_
        · exact fun r hr => (hbLeb_deriv r hr).continuousAt.continuousWithinAt
        · exact fun r hr => (hbLeb_deriv r (interior_subset hr)).differentiableAt.differentiableWithinAt
        · intro r hr
          rw [(hbLeb_deriv r (interior_subset hr)).deriv]
          exact hbLeb_deriv_nn r (interior_subset hr)
      intro r hr
      rw [hb_eq_bLeb 0 ⟨le_rfl, by norm_num⟩, hb_eq_bLeb r hr]
      exact hmono ⟨le_rfl, by norm_num⟩ hr hr.1

end CorrMonotone

/-! ### Part 5: Section 6.3 Width Derivative Inequality (`eq:widthderiv`) -/
section WidthDerivIneq

variable {d : ℕ}

private lemma tendsto_integral_gaussMollifyGrad_suppFunc
    (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    {D : ℝ} (hD : 0 ≤ D) (hS_bd : ∀ y ∈ S, ‖y‖ ≤ 2 * D) :
    Tendsto (fun n : ℕ => ∫ v, gaussMollifyGrad (suppFunc (S : Set (EuclideanSpace ℝ (Fin d))))
        (((n : ℝ) + 1)⁻¹) v ∂stdGauss d) atTop
      (nhds (∫ v, finsetArgmax S hS v ∂stdGauss d)) := by
  let h : EuclideanSpace ℝ (Fin d) → ℝ := suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))
  have hh_lip : ∀ x y, |h x - h y| ≤ (2 * D) * ‖x - y‖ :=
    fun x y => suppFunc_lipschitz (Finset.coe_nonempty.mpr hS) hS_bd x y
  have hh_poly := hasPolyGrowth_of_lipschitz (by positivity) hh_lip
  let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
  have hε_pos : ∀ n, 0 < ε n := fun n => by dsimp [ε]; positivity
  have hε_le1 : ∀ n, ε n ≤ 1 := fun n => by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
  let Y := finsetArgmax S hS
  have hY_bd : ∀ v, ‖Y v‖ ≤ 2 * D := fun v => hS_bd _ (finsetArgmax_mem S hS v)
  have hae_unique : ∀ᵐ v ∂stdGauss d, ∀ a ∈ S, a ≠ Y v → inner ℝ v a < inner ℝ v (Y v) := by
    let T : Set (EuclideanSpace ℝ (Fin d)) :=
      ⋃ (a ∈ S) (b ∈ S) (_ : a ≠ b), {v | inner ℝ (a - b) v = 0}
    have hT0 : stdGauss d T = 0 := by
      refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun a _ => ?_
      refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun b _ => ?_
      refine measure_iUnion_null fun hab => stdGauss_affine_hyperplane_zero (sub_ne_zero.mpr hab) 0
    have hae : ∀ᵐ v ∂stdGauss d, v ∉ T := by rw [ae_iff]; simpa using hT0
    filter_upwards [hae] with v hv a ha hne
    have hle : inner ℝ v a ≤ inner ℝ v (Y v) := by
      rw [inner_finsetArgmax_eq_suppFunc S hS v, suppFunc_finset_eq S hS v]
      exact Finset.le_sup' (fun x => inner ℝ v x) ha
    refine lt_of_le_of_ne hle fun heq => hv ?_
    refine Set.mem_biUnion ha (Set.mem_biUnion (finsetArgmax_mem S hS v) ?_)
    refine Set.mem_iUnion.mpr ⟨hne, ?_⟩
    rw [Set.mem_ofPred_eq, inner_sub_left, real_inner_comm v a, real_inner_comm v (Y v)]
    dsimp [Y] at heq; linarith
  have hae_lim : ∀ᵐ v ∂stdGauss d,
      Tendsto (fun n => gaussMollifyGrad h (ε n) v) atTop (nhds (Y v)) := by
    filter_upwards [hae_unique] with v huniq
    -- Strict local maximizer radius `δ > 0`: for `‖x - v‖ < δ`, `Y x = Y v`!
    have hδ_ex : ∃ δ : ℝ, 0 < δ ∧ ∀ x : EuclideanSpace ℝ (Fin d), ‖x - v‖ < δ → Y x = Y v := by
      classical
      let S' := S.erase (Y v)
      by_cases hS' : S'.Nonempty
      · let γ0 := S'.inf' hS' (fun a => inner ℝ v (Y v) - inner ℝ v a)
        have hγ0_pos : 0 < γ0 := by
          rw [Finset.lt_inf'_iff]; intro a ha
          have ⟨hne, haS⟩ := Finset.mem_erase.mp ha
          linarith [huniq a haS hne]
        refine ⟨γ0 / (4 * D + 1), by positivity, fun x hx => ?_⟩
        by_contra hne
        have haS : Y x ∈ S := finsetArgmax_mem S hS x
        have hγa : γ0 ≤ inner ℝ v (Y v) - inner ℝ v (Y x) :=
          Finset.inf'_le (fun a => inner ℝ v (Y v) - inner ℝ v a) (Finset.mem_erase.mpr ⟨hne, haS⟩)
        have hdiff : |inner ℝ (x - v) (Y x - Y v)| ≤ 4 * D * ‖x - v‖ := by
          calc _ ≤ ‖x - v‖ * ‖Y x - Y v‖ := abs_real_inner_le_norm _ _
            _ ≤ ‖x - v‖ * (‖Y x‖ + ‖Y v‖) := mul_le_mul_of_nonneg_left (norm_sub_le _ _) (norm_nonneg _)
            _ ≤ ‖x - v‖ * (2 * D + 2 * D) := mul_le_mul_of_nonneg_left (add_le_add (hY_bd x) (hY_bd v)) (norm_nonneg _)
            _ = 4 * D * ‖x - v‖ := by ring
        have hlt : 4 * D * ‖x - v‖ < γ0 := by
          have h1 : ‖x - v‖ * (4 * D + 1) < γ0 := (lt_div_iff₀ (by positivity)).mp hx
          nlinarith [norm_nonneg (x - v)]
        have hexp : inner ℝ x (Y x) - inner ℝ x (Y v) =
            (inner ℝ v (Y x) - inner ℝ v (Y v)) + inner ℝ (x - v) (Y x - Y v) := by
          rw [inner_sub_left, inner_sub_right, inner_sub_right]; ring
        have hmax : inner ℝ x (Y v) ≤ inner ℝ x (Y x) := by
          rw [inner_finsetArgmax_eq_suppFunc S hS x, suppFunc_finset_eq S hS x]
          exact Finset.le_sup' (fun a => inner ℝ x a) (finsetArgmax_mem S hS v)
        linarith [(abs_le.mp hdiff).2]
      · refine ⟨1, zero_lt_one, fun x _ => ?_⟩
        by_contra hne
        exact hS' ⟨Y x, Finset.mem_erase.mpr ⟨hne, finsetArgmax_mem S hS x⟩⟩
    obtain ⟨δ, hδ_pos, hY_loc⟩ := hδ_ex
    rw [Metric.tendsto_atTop]
    intro η hη
    let C1 : ℝ := (4 * D) * Real.sqrt d / δ
    obtain ⟨M0, hM0⟩ := exists_nat_gt (C1 / η)
    refine ⟨M0, fun n hn => ?_⟩
    rw [dist_eq_norm]
    obtain ⟨hpn_nn, hpn_sum, hgrad_n⟩ := gaussMollifyGrad_suppFunc_eq_sum S hS (hε_pos n) (hε_le1 n) v
    let pn : EuclideanSpace ℝ (Fin d) → ℝ := fun y =>
      (stdGauss d {z | Y (v + ε n • z) = y}).toReal
    have hdiff : gaussMollifyGrad h (ε n) v - Y v = ∑ y ∈ S, pn y • (y - Y v) := by
      rw [hgrad_n]
      calc (∑ y ∈ S, pn y • y) - Y v
          = (∑ y ∈ S, pn y • y) - (∑ y ∈ S, pn y) • Y v := by rw [hpn_sum, one_smul]
        _ = (∑ y ∈ S, pn y • y) - ∑ y ∈ S, pn y • Y v := by rw [Finset.sum_smul]
        _ = ∑ y ∈ S, (pn y • y - pn y • Y v) := (Finset.sum_sub_distrib _ _).symm
        _ = ∑ y ∈ S, pn y • (y - Y v) := Finset.sum_congr rfl fun y _ => (smul_sub _ _ _).symm
    have hnorm_le : ‖gaussMollifyGrad h (ε n) v - Y v‖ ≤ (4 * D) * (1 - pn (Y v)) := by
      classical
      rw [hdiff, ← Finset.add_sum_erase _ _ (finsetArgmax_mem S hS v), sub_self, smul_zero, zero_add]
      calc ‖∑ y ∈ S.erase (Y v), pn y • (y - Y v)‖
          ≤ ∑ y ∈ S.erase (Y v), ‖pn y • (y - Y v)‖ := norm_sum_le _ _
        _ ≤ ∑ y ∈ S.erase (Y v), pn y * (4 * D) := Finset.sum_le_sum fun y hy => by
            rw [norm_smul, Real.norm_of_nonneg (hpn_nn y (Finset.mem_of_mem_erase hy))]
            refine mul_le_mul_of_nonneg_left ?_ (hpn_nn y (Finset.mem_of_mem_erase hy))
            calc ‖y - Y v‖ ≤ ‖y‖ + ‖Y v‖ := norm_sub_le _ _
              _ ≤ 2 * D + 2 * D := add_le_add (hS_bd y (Finset.mem_of_mem_erase hy)) (hY_bd v)
              _ = 4 * D := by ring
        _ = (4 * D) * ∑ y ∈ S.erase (Y v), pn y := by rw [← Finset.sum_mul, mul_comm]
        _ = (4 * D) * (1 - pn (Y v)) := by
            congr 1
            have h1 := Finset.add_sum_erase S pn (finsetArgmax_mem S hS v)
            linarith [hpn_sum]
    -- Bound `1 - pn (Y v)` via Markov's inequality on `‖z‖`!
    have hsub : {z : EuclideanSpace ℝ (Fin d) | Y (v + ε n • z) = Y v}ᶜ ⊆
        {z : EuclideanSpace ℝ (Fin d) | δ / ε n ≤ ‖z‖} := by
      intro z hz
      simp only [Set.mem_compl_iff, Set.mem_ofPred_eq] at hz ⊢
      by_contra hlt
      push Not at hlt
      have hlt' : ‖(v + ε n • z) - v‖ < δ := by
        rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos (hε_pos n)]
        have := (lt_div_iff₀ (hε_pos n)).mp hlt; linarith
      exact hz (hY_loc _ hlt')
    have haff_meas : Measurable (fun z : EuclideanSpace ℝ (Fin d) => v + ε n • z) :=
      (by fun_prop : Continuous fun z : EuclideanSpace ℝ (Fin d) => v + ε n • z).measurable
    have hmeas_Y : MeasurableSet {z : EuclideanSpace ℝ (Fin d) | Y (v + ε n • z) = Y v} :=
      ((measurable_finsetArgmax S hS).comp haff_meas) (measurableSet_singleton (Y v))
    have hcompl_eq : 1 - pn (Y v) = (stdGauss d {z | Y (v + ε n • z) = Y v}ᶜ).toReal := by
      dsimp [pn]
      rw [measure_compl hmeas_Y (measure_ne_top (stdGauss d) _), measure_univ,
        ENNReal.toReal_sub_of_le (prob_le_one) ENNReal.one_ne_top, ENNReal.toReal_one]
    have hmarkov : (stdGauss d {z : EuclideanSpace ℝ (Fin d) | δ / ε n ≤ ‖z‖}).toReal ≤
        ε n * Real.sqrt d / δ := by
      have hnorm_int : Integrable (fun z : EuclideanSpace ℝ (Fin d) => ‖z‖) (stdGauss d) := by
        simpa using stdGauss_integrable_norm_pow d 1
      have hm := mul_meas_ge_le_integral_of_nonneg (μ := stdGauss d) (f := fun z => ‖z‖)
        (Filter.Eventually.of_forall fun z => norm_nonneg z) hnorm_int (δ / ε n)
      have hle : (δ / ε n) * (stdGauss d {z | δ / ε n ≤ ‖z‖}).toReal ≤ Real.sqrt d :=
        le_trans hm (stdGauss_integral_norm_le d)
      have hpos : 0 < δ / ε n := div_pos hδ_pos (hε_pos n)
      have h1 := (le_div_iff₀' hpos).mpr hle
      refine le_trans h1 (le_of_eq ?_)
      field_simp [hδ_pos.ne', (hε_pos n).ne']
    have h1_sub : 1 - pn (Y v) ≤ ε n * Real.sqrt d / δ := by
      rw [hcompl_eq]
      exact le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)) hmarkov
    calc ‖gaussMollifyGrad h (ε n) v - Y v‖
        ≤ (4 * D) * (ε n * Real.sqrt d / δ) := le_trans hnorm_le (mul_le_mul_of_nonneg_left h1_sub (by positivity))
      _ = ε n * C1 := by dsimp [C1]; ring
      _ < η := by
          have h1 : (M0 : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
          have h2 : C1 / η < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hη).mp h2
          dsimp [ε]; rw [inv_mul_lt_iff₀ (by positivity)]; linarith
  exact MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
    (fun _ => 2 * D)
    (fun n => (continuous_gaussMollifyGrad hh_poly (hε_pos n) (hε_le1 n)).aestronglyMeasurable)
    (integrable_const (2 * D))
    (fun n => Filter.Eventually.of_forall fun v =>
      norm_gaussMollifyGrad_le (by positivity) hh_lip (hε_pos n) v)
    hae_lim

/-- **Width Derivative Inequality (`eq:widthderiv`, Section 6.3)**!
For any convex `Kl`-Lipschitz `l`, nonempty finite `S ⊆ closedBall 0 (2 D)`, matrix `C`,
vector `a`, and `B_val` with `∀ y ∈ S, l (a + C y) ≤ B_val`, and any `N ≥ 1`:
```
tr(Cᵀ M C U) ≤ 8 N² ‖C‖ ((B_val - F + tr M - ⟨g, a + C s⟩) + 2⁻ᴺ ‖C‖ Kl (2 D))
```
where `F = gaussSmooth l 0`, `g = gaussGrad l 0`, `M = gaussHessMat l 0`,
`U = supportCovMat S hS`, and `s = ∫ v, finsetArgmax S hS v ∂stdGauss d`. -/
theorem width_deriv_ineq {N : ℕ} (hN : 1 ≤ N)
    {l : EuclideanSpace ℝ (Fin d) → ℝ} {Kl D B_val : ℝ}
    (hKl : 0 ≤ Kl) (hD : 0 ≤ D)
    (hl_lip : ∀ x y, |l x - l y| ≤ Kl * ‖x - y‖)
    (hl_conv : ConvexOn ℝ Set.univ l)
    (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (hS_bd : ∀ y ∈ S, ‖y‖ ≤ 2 * D)
    (C : Matrix (Fin d) (Fin d) ℝ) (a : EuclideanSpace ℝ (Fin d))
    (hB : ∀ y ∈ S, l (a + matApply C y) ≤ B_val) :
    (Cᵀ * gaussHessMat l 0 * C * supportCovMat S hS).trace ≤
      8 * (N : ℝ) ^ 2 * matOpNorm C *
        ((B_val - gaussSmooth l 0 + (gaussHessMat l 0).trace -
            inner ℝ (gaussGrad l 0)
              (a + matApply C (∫ v, finsetArgmax S hS v ∂stdGauss d))) +
          (1 / 2 : ℝ) ^ N * matOpNorm C * Kl * (2 * D)) := by
  by_cases hC0 : matOpNorm C = 0
  · have hC_zero : C = 0 := by
      ext i j
      have h1 := norm_matApply_le C (EuclideanSpace.single j (1 : ℝ))
      rw [hC0, zero_mul] at h1
      have h0 : matApply C (EuclideanSpace.single j (1 : ℝ)) = 0 :=
        norm_eq_zero.mp (le_antisymm h1 (norm_nonneg _))
      have hi := congrFun (congrArg WithLp.ofLp h0) i
      simpa [matApply_apply] using hi
    rw [hC0, hC_zero]; simp
  have hcNorm_pos : 0 < matOpNorm C := lt_of_le_of_ne (matOpNorm_nonneg C) (Ne.symm hC0)
  let cNorm := matOpNorm C
  have hcNorm_ne : cNorm ≠ 0 := hcNorm_pos.ne'
  obtain ⟨U, E, σ, hσ_bd, hsvd⟩ := svd_factorization C
  let γ : Fin d → ℝ := fun i => σ i / cNorm
  have hγ_bd : ∀ i : Fin d, 0 ≤ γ i ∧ γ i ≤ 1 := fun i =>
    ⟨div_nonneg (hσ_bd i).1 hcNorm_pos.le, (div_le_one hcNorm_pos).mpr (hσ_bd i).2⟩
  have hγ_abs : ∀ i : Fin d, |γ i| ≤ 1 := fun i => by rw [abs_of_nonneg (hγ_bd i).1]; exact (hγ_bd i).2
  let h : EuclideanSpace ℝ (Fin d) → ℝ := suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))
  have hh_lip : ∀ x y, |h x - h y| ≤ (2 * D) * ‖x - y‖ :=
    fun x y => suppFunc_lipschitz (Finset.coe_nonempty.mpr hS) hS_bd x y
  have hh_conv : ConvexOn ℝ Set.univ h := suppFunc_convexOn (Finset.coe_nonempty.mpr hS) hS_bd
  have hl_poly := hasPolyGrowth_of_lipschitz hKl hl_lip
  have hh_poly := hasPolyGrowth_of_lipschitz (by positivity : 0 ≤ 2 * D) hh_lip
  -- Prove for each mollification scale `ε_n = (n + 1)⁻¹`, then pass `n → ∞`!
  let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
  have hε_pos : ∀ n, 0 < ε n := fun n => by dsimp [ε]; positivity
  have hε_le1 : ∀ n, ε n ≤ 1 := fun n => by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
  have hstep : ∀ n : ℕ,
      let lε := gaussMollify l (ε n)
      let hε := gaussMollify h (ε n)
      let sε := ∫ v, gaussMollifyGrad h (ε n) v ∂stdGauss d
      (Cᵀ * gaussHessMat lε 0 * C * gaussHessMat hε 0).trace ≤
        8 * (N : ℝ) ^ 2 * cNorm *
          ((B_val + ε n * Kl * Real.sqrt d - gaussSmooth lε 0 + (gaussHessMat lε 0).trace -
              inner ℝ (gaussGrad lε 0) (a + matApply C sε)) +
            (1 / 2 : ℝ) ^ N * cNorm * Kl * (2 * D)) := by
    intro n lε hε sε
    have hlε_lip := gaussMollify_lipschitz hKl hl_lip (hε_pos n) (hε_le1 n)
    have hhε_lip := gaussMollify_lipschitz (by positivity : 0 ≤ 2 * D) hh_lip (hε_pos n) (hε_le1 n)
    have hlε_poly := hasPolyGrowth_of_lipschitz hKl hlε_lip
    have hhε_poly := hasPolyGrowth_of_lipschitz (by positivity : 0 ≤ 2 * D) hhε_lip
    have hgl_cont := continuous_gaussMollifyGrad hl_poly (hε_pos n) (hε_le1 n)
    have hgh_cont := continuous_gaussMollifyGrad hh_poly (hε_pos n) (hε_le1 n)
    have hgl_poly : HasPolyGrowth (fun x => ‖gaussMollifyGrad l (ε n) x‖) :=
      ⟨hgl_cont.norm.measurable, Kl, 0, hKl, fun x => by
        rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]; exact norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) x⟩
    have hgh_poly : HasPolyGrowth (fun x => ‖gaussMollifyGrad h (ε n) x‖) :=
      ⟨hgh_cont.norm.measurable, 2 * D, 0, by positivity, fun x => by
        rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]; exact norm_gaussMollifyGrad_le (by positivity) hh_lip (hε_pos n) x⟩
    let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun w => U.symm (gaussMollifyGrad l (ε n) (U w))
    let G : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun v => WithLp.toLp 2 fun i => cNorm * γ i * (E.symm (gaussMollifyGrad h (ε n) (E v)) i)
    have hF_meas : Measurable F := (U.symm.continuous.comp (hgl_cont.comp U.continuous)).measurable
    have hG_meas : Measurable G :=
      ((PiLp.continuous_toLp 2 (fun _ : Fin d => ℝ)).comp (continuous_pi fun i =>
        continuous_const.mul ((EuclideanSpace.proj i).continuous.comp
          (E.symm.continuous.comp (hgh_cont.comp E.continuous))))).measurable
    have hF_bd : ∀ w, ‖F w‖ ≤ Kl := fun w => by
      dsimp [F]; rw [U.symm.norm_map]; exact norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) _
    have hG_bd : ∀ v, ‖G v‖ ≤ cNorm * (2 * D) := fun v => by
      have hsq : ‖G v‖ ^ 2 ≤ (cNorm * (2 * D)) ^ 2 := by
        rw [EuclideanSpace.norm_sq_eq]
        calc ∑ i : Fin d, ‖G v i‖ ^ 2
            = ∑ i : Fin d, (cNorm * γ i) ^ 2 * ‖(E.symm (gaussMollifyGrad h (ε n) (E v))) i‖ ^ 2 :=
              Finset.sum_congr rfl fun i _ => by
                dsimp [G]
                rw [abs_mul, mul_pow, sq_abs]
          _ ≤ ∑ i : Fin d, cNorm ^ 2 * ‖(E.symm (gaussMollifyGrad h (ε n) (E v))) i‖ ^ 2 :=
              Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (by
                rw [mul_pow]
                exact mul_le_of_le_one_right (sq_nonneg _) (by nlinarith [(hγ_bd i).1, (hγ_bd i).2])) (sq_nonneg _)
          _ = cNorm ^ 2 * ‖E.symm (gaussMollifyGrad h (ε n) (E v))‖ ^ 2 := by
              rw [← Finset.mul_sum, EuclideanSpace.norm_sq_eq]
          _ ≤ cNorm ^ 2 * (2 * D) ^ 2 := mul_le_mul_of_nonneg_left (by
              rw [E.symm.norm_map]
              exact pow_le_pow_left₀ (norm_nonneg _) (norm_gaussMollifyGrad_le (by positivity) hh_lip (hε_pos n) _) 2)
              (sq_nonneg _)
          _ = (cNorm * (2 * D)) ^ 2 := by ring
      nlinarith [norm_nonneg (G v), mul_nonneg hcNorm_pos.le (by positivity : 0 ≤ 2 * D)]
    let B' : ℝ := B_val + ε n * Kl * Real.sqrt d - gaussSmooth lε 0 + (gaussHessMat lε 0).trace -
      inner ℝ (gaussGrad lε 0) a
    -- Verify `b 0 ≤ b r ≤ B'` on `[0, 1/2]`!
    have hb_bounds : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
        let b : ℝ → ℝ := fun r =>
          ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d) ∂stdGauss d
        b 0 ≤ b r ∧ b r ≤ B' := by
      intro r hr b
      refine ⟨corr_b_monotone_on_half hKl (by positivity) hcNorm_pos.le hl_lip hh_lip hl_conv hh_conv
        (hε_pos n) (hε_le1 n) U E hγ_bd r hr, ?_⟩
      -- Pointwise convexity bound: `⟨F w, G v⟩ = ⟨∇ lε (U w), C ∇ hε (E v)⟩`
      -- `≤ (B_val + ε n Kl √d) - lε(U w) + ⟨∇ lε(U w), U w⟩ - ⟨∇ lε(U w), a⟩`!
      have hFG_eq : ∀ w v : EuclideanSpace ℝ (Fin d),
          inner ℝ (F w) (G v) = inner ℝ (gaussMollifyGrad l (ε n) (U w))
            (matApply C (gaussMollifyGrad h (ε n) (E v))) := fun w v => by
        have h1 : matApply C (gaussMollifyGrad h (ε n) (E v)) = U (G v) := by
          have hE : gaussMollifyGrad h (ε n) (E v) = E (E.symm (gaussMollifyGrad h (ε n) (E v))) :=
            (E.apply_symm_apply _).symm
          rw [hE, matApply_of_svd hsvd]
          congr 1; ext i; dsimp [G, γ]
          field_simp [hcNorm_ne]
        rw [h1]; dsimp [F]
        rw [← U.inner_map_map (U.symm _) (G v), U.apply_symm_apply]
      have hpt : ∀ w v : EuclideanSpace ℝ (Fin d),
          inner ℝ (F w) (G v) ≤
            (B_val + ε n * Kl * Real.sqrt d) - lε (U w) +
              inner ℝ (gaussMollifyGrad l (ε n) (U w)) (U w) -
              inner ℝ (gaussMollifyGrad l (ε n) (U w)) a := fun w v => by
        rw [hFG_eq w v]
        have hc := gaussMollifyGrad_convex_ineq hKl hl_lip hl_conv (hε_pos n) (hε_le1 n)
          (U w) (a + matApply C (gaussMollifyGrad h (ε n) (E v)))
        have hup := gaussMollify_suppFunc_upper hKl hl_lip hl_conv S hS C a hB (hε_pos n) (hε_le1 n) (E v)
        rw [inner_sub_right, inner_add_right] at hc
        dsimp [lε] at *; linarith
      -- Integrate over `z` (bound independent of `z`), then over `w` using rotational invariance of `U`!
      have hmpU : MeasurePreserving U (stdGauss d) (stdGauss d) :=
        ⟨U.continuous.measurable, stdGauss_map_linearIsometryEquiv U⟩
      have hint_w_rhs : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          (B_val + ε n * Kl * Real.sqrt d) - lε w +
            inner ℝ (gaussMollifyGrad l (ε n) w) w -
            inner ℝ (gaussMollifyGrad l (ε n) w) a) (stdGauss d) := by
        have h1 : Integrable lε (stdGauss d) := by simpa using integrable_hasPolyGrowth_shift hlε_poly 0
        have h2 : Integrable (fun w => inner ℝ (gaussMollifyGrad l (ε n) w) w) (stdGauss d) :=
          Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul Kl)
            (hgl_cont.inner continuous_id).aestronglyMeasurable (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, pow_one]
              calc |inner ℝ (gaussMollifyGrad l (ε n) w) w| ≤ ‖gaussMollifyGrad l (ε n) w‖ * ‖w‖ := abs_real_inner_le_norm _ _
                _ ≤ Kl * (1 + ‖w‖) := by have := norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) w; nlinarith [norm_nonneg w])
        have h3 : Integrable (fun w => inner ℝ (gaussMollifyGrad l (ε n) w) a) (stdGauss d) :=
          Integrable.of_bound (hgl_cont.inner continuous_const).aestronglyMeasurable (Kl * ‖a‖)
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs]; exact le_trans (abs_real_inner_le_norm _ _)
                (mul_le_mul_of_nonneg_right (norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) w) (norm_nonneg a)))
        exact (((integrable_const _).sub h1).add h2).sub h3
      have hint_z : ∀ w, Integrable (fun z => inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z))) (stdGauss d) :=
        fun w => Integrable.of_bound
          ((continuous_const.inner continuous_id).measurable.comp
            (hG_meas.comp ((measurable_corrGauss _).comp (measurable_const.prodMk measurable_id)))).aestronglyMeasurable
          (Kl * (cNorm * (2 * D))) (Filter.Eventually.of_forall fun z => by
            rw [Real.norm_eq_abs]; exact le_trans (abs_real_inner_le_norm _ _) (mul_le_mul (hF_bd w) (hG_bd _) (norm_nonneg _) hKl))
      have hint_b : Integrable (fun w => ∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d) (stdGauss d) := by
        have hj : Measurable (Function.uncurry fun w z => inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z))) :=
          (continuous_fst.inner continuous_snd).measurable.comp ((hF_meas.comp measurable_fst).prodMk (hG_meas.comp (measurable_corrGauss _)))
        refine Integrable.of_bound (hj.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable.aestronglyMeasurable
          (Kl * (cNorm * (2 * D))) (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs]
            calc |∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d|
                ≤ ∫ z, |inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z))| ∂stdGauss d := abs_integral_le_integral_abs
              _ ≤ ∫ _z, (Kl * (cNorm * (2 * D))) ∂stdGauss d := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
                  (Filter.Eventually.of_forall fun z => le_trans (abs_real_inner_le_norm _ _)
                    (mul_le_mul (hF_bd w) (hG_bd _) (norm_nonneg _) hKl))
              _ = Kl * (cNorm * (2 * D)) := by rw [integral_const, probReal_univ, one_smul])
      have hstep1 : b r ≤ ∫ w, ((B_val + ε n * Kl * Real.sqrt d) - lε (U w) +
          inner ℝ (gaussMollifyGrad l (ε n) (U w)) (U w) -
          inner ℝ (gaussMollifyGrad l (ε n) (U w)) a) ∂stdGauss d := by
        have hcomp_int : Integrable (fun w => (B_val + ε n * Kl * Real.sqrt d) - lε (U w) +
            inner ℝ (gaussMollifyGrad l (ε n) (U w)) (U w) -
            inner ℝ (gaussMollifyGrad l (ε n) (U w)) a) (stdGauss d) :=
          (hmpU.integrable_comp_emb U.toHomeomorph.measurableEmbedding).mpr hint_w_rhs
        refine integral_mono hint_b hcomp_int fun w => ?_
        calc ∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d
            ≤ ∫ _z, ((B_val + ε n * Kl * Real.sqrt d) - lε (U w) +
                inner ℝ (gaussMollifyGrad l (ε n) (U w)) (U w) -
                inner ℝ (gaussMollifyGrad l (ε n) (U w)) a) ∂stdGauss d :=
              integral_mono (hint_z w) (integrable_const _) (fun z => hpt w _)
          _ = _ := by rw [integral_const, probReal_univ, one_smul]
      have hrot_eq : ∫ w, ((B_val + ε n * Kl * Real.sqrt d) - lε (U w) +
            inner ℝ (gaussMollifyGrad l (ε n) (U w)) (U w) -
            inner ℝ (gaussMollifyGrad l (ε n) (U w)) a) ∂stdGauss d =
          ∫ w, ((B_val + ε n * Kl * Real.sqrt d) - lε w +
            inner ℝ (gaussMollifyGrad l (ε n) w) w -
            inner ℝ (gaussMollifyGrad l (ε n) w) a) ∂stdGauss d :=
        hmpU.integral_comp U.toHomeomorph.measurableEmbedding (fun w =>
          (B_val + ε n * Kl * Real.sqrt d) - lε w +
            inner ℝ (gaussMollifyGrad l (ε n) w) w -
            inner ℝ (gaussMollifyGrad l (ε n) w) a)
      -- Identify the 4 terms of the `stdGauss d` integral as `B'`!
      have htr_id : ∫ w, inner ℝ (gaussMollifyGrad l (ε n) w) w ∂stdGauss d = (gaussHessMat lε 0).trace := by
        rw [Matrix.trace]; simp only [Matrix.diag_apply, gaussHessMat, Matrix.of_apply]
        have hi_eq : ∀ i : Fin d,
            gaussHessBilin lε 0 (EuclideanSpace.single i 1) (EuclideanSpace.single i 1) =
              ∫ w, gaussMollifyGrad l (ε n) w i * w i ∂stdGauss d := fun i => by
          have h1 := gaussHessBilin_eq_integral_fderiv hlε_poly hgl_cont hgl_poly
            (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) 0
            (EuclideanSpace.single i 1) (EuclideanSpace.single i 1)
          rw [h1]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
          simp [EuclideanSpace.inner_single_right, EuclideanSpace.inner_single_left]
        simp_rw [hi_eq]
        have hint_i : ∀ i : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
            gaussMollifyGrad l (ε n) w i * w i) (stdGauss d) := fun i =>
          Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul Kl)
            (((EuclideanSpace.proj i).continuous.comp hgl_cont).mul (EuclideanSpace.proj i).continuous).aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, abs_mul, pow_one]
              have h1 := le_trans (by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (gaussMollifyGrad l (ε n) w) i)
                (norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) w)
              have h2 : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
              nlinarith [mul_le_mul h1 h2 (abs_nonneg _) hKl])
        rw [← integral_finsetSum Finset.univ fun i _ => hint_i i]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        dsimp only; rw [EuclideanSpace.inner_eq_star_dotProduct]; simp only [dotProduct, star_trivial]
        exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
      have hg_id : ∫ w, inner ℝ (gaussMollifyGrad l (ε n) w) a ∂stdGauss d = inner ℝ (gaussGrad lε 0) a := by
        have h1 := gaussGrad_inner_eq_integral_fderiv hlε_poly hgl_cont hgl_poly
          (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) 0 a
        simpa using h1.symm
      have hint1 : Integrable lε (stdGauss d) := by simpa using integrable_hasPolyGrowth_shift hlε_poly 0
      have hint2 : Integrable (fun w => inner ℝ (gaussMollifyGrad l (ε n) w) w) (stdGauss d) :=
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul Kl)
          (hgl_cont.inner continuous_id).aestronglyMeasurable (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, pow_one]
            calc |inner ℝ (gaussMollifyGrad l (ε n) w) w| ≤ ‖gaussMollifyGrad l (ε n) w‖ * ‖w‖ := abs_real_inner_le_norm _ _
              _ ≤ Kl * (1 + ‖w‖) := by have := norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) w; nlinarith [norm_nonneg w])
      have hint3 : Integrable (fun w => inner ℝ (gaussMollifyGrad l (ε n) w) a) (stdGauss d) :=
        Integrable.of_bound (hgl_cont.inner continuous_const).aestronglyMeasurable (Kl * ‖a‖)
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs]; exact le_trans (abs_real_inner_le_norm _ _)
              (mul_le_mul_of_nonneg_right (norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n) w) (norm_nonneg a)))
      have heval_B' : ∫ w, ((B_val + ε n * Kl * Real.sqrt d) - lε w +
            inner ℝ (gaussMollifyGrad l (ε n) w) w -
            inner ℝ (gaussMollifyGrad l (ε n) w) a) ∂stdGauss d = B' := by
        have ha1 : Integrable (fun w => (B_val + ε n * Kl * Real.sqrt d) - lε w) (stdGauss d) :=
          (integrable_const _).sub hint1
        have ha2 : Integrable (fun w => (B_val + ε n * Kl * Real.sqrt d) - lε w +
            inner ℝ (gaussMollifyGrad l (ε n) w) w) (stdGauss d) := ha1.add hint2
        rw [integral_sub ha2 hint3, integral_add ha1 hint2, integral_sub (integrable_const _) hint1,
          integral_const, probReal_univ, one_smul, htr_id, hg_id]
        dsimp [B', gaussSmooth]; simp only [zero_add]
      linarith
    -- Apply `gaussian_corr_one_sided_deriv_le` to `(F, G, γ)`!
    have hcm := gaussian_corr_one_sided_deriv_le hN hF_meas hG_meas hKl (by positivity : 0 ≤ cNorm * (2 * D))
      hF_bd hG_bd hγ_abs hb_bounds
    -- Identify `b 0 = inner ℝ (gaussGrad lε 0) (matApply C sε)`!
    have hb0_eq : ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun _ => 0) w z)) ∂stdGauss d) ∂stdGauss d =
        inner ℝ (gaussGrad lε 0) (matApply C sε) := by
      have hcorr0 : ∀ w z : EuclideanSpace ℝ (Fin d), corrGauss (fun _ => 0) w z = z := fun w z => by
        ext i; simp [corrGauss]
      simp_rw [hcorr0]
      have hG_int : Integrable G (stdGauss d) := Integrable.of_bound hG_meas.aestronglyMeasurable
        (cNorm * (2 * D)) (Filter.Eventually.of_forall hG_bd)
      have hF_int : Integrable F (stdGauss d) := Integrable.of_bound hF_meas.aestronglyMeasurable
        Kl (Filter.Eventually.of_forall hF_bd)
      have hinner_z : ∀ w, ∫ z, inner ℝ (F w) (G z) ∂stdGauss d = inner ℝ (F w) (∫ z, G z ∂stdGauss d) := fun w => by
        change ∫ z, innerSL ℝ (F w) (G z) ∂stdGauss d = innerSL ℝ (F w) (∫ z, G z ∂stdGauss d)
        exact (innerSL ℝ (F w)).integral_comp_comm hG_int
      simp_rw [hinner_z]
      have hinner_w : ∫ w, inner ℝ (F w) (∫ z, G z ∂stdGauss d) ∂stdGauss d =
          inner ℝ (∫ w, F w ∂stdGauss d) (∫ z, G z ∂stdGauss d) := by
        have hcomm : (fun w => inner ℝ (F w) (∫ z, G z ∂stdGauss d)) =
            fun w => innerSL ℝ (∫ z, G z ∂stdGauss d) (F w) := funext fun w => real_inner_comm _ _
        rw [hcomm, (innerSL ℝ (∫ z, G z ∂stdGauss d)).integral_comp_comm hF_int, innerSL_apply_apply, real_inner_comm]
      rw [hinner_w]
      -- Identify `U (∫ F) = gaussGrad lε 0` and `U (∫ G) = matApply C sε`!
      have hUF : U (∫ w, F w ∂stdGauss d) = gaussGrad lε 0 := by
        change U.toContinuousLinearMap (∫ w, F w ∂stdGauss d) = gaussGrad lε 0
        rw [← U.toContinuousLinearMap.integral_comp_comm hF_int]
        have hrew : (fun w => U (F w)) = fun w => gaussMollifyGrad l (ε n) (U w) := by
          funext w; dsimp [F]; exact U.apply_symm_apply _
        change ∫ w, U (F w) ∂stdGauss d = gaussGrad lε 0
        rw [hrew]
        have hgl_int : Integrable (gaussMollifyGrad l (ε n)) (stdGauss d) :=
          Integrable.of_bound hgl_cont.aestronglyMeasurable Kl
            (Filter.Eventually.of_forall (norm_gaussMollifyGrad_le hKl hl_lip (hε_pos n)))
        have hmpU : MeasurePreserving U (stdGauss d) (stdGauss d) :=
          ⟨U.continuous.measurable, stdGauss_map_linearIsometryEquiv U⟩
        rw [hmpU.integral_comp U.toHomeomorph.measurableEmbedding (gaussMollifyGrad l (ε n))]
        ext i
        have hi := gaussGrad_inner_eq_integral_fderiv hlε_poly hgl_cont hgl_poly
          (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) 0 (EuclideanSpace.single i 1)
        simp only [zero_add] at hi
        rw [show (∫ w, gaussMollifyGrad l (ε n) w ∂stdGauss d) i =
            inner ℝ (∫ w, gaussMollifyGrad l (ε n) w ∂stdGauss d) (EuclideanSpace.single i 1) by
              simp [EuclideanSpace.inner_single_right],
          show gaussGrad lε 0 i = inner ℝ (gaussGrad lε 0) (EuclideanSpace.single i 1) by
            simp [EuclideanSpace.inner_single_right], hi]
        rw [real_inner_comm (EuclideanSpace.single i (1 : ℝ))]
        change innerSL ℝ (EuclideanSpace.single i (1 : ℝ)) (∫ w, gaussMollifyGrad l (ε n) w ∂stdGauss d) = _
        rw [← (innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).integral_comp_comm hgl_int]
        exact integral_congr_ae (Filter.Eventually.of_forall fun w => by
          simp [innerSL_apply_apply, real_inner_comm (EuclideanSpace.single i (1 : ℝ))])
      have hUG : U (∫ v, G v ∂stdGauss d) = matApply C sε := by
        change U.toContinuousLinearMap (∫ v, G v ∂stdGauss d) = matApply C sε
        rw [← U.toContinuousLinearMap.integral_comp_comm hG_int]
        have hrew : (fun v => U (G v)) = fun v => matApply C (gaussMollifyGrad h (ε n) (E v)) := by
          funext v
          have hE : gaussMollifyGrad h (ε n) (E v) = E (E.symm (gaussMollifyGrad h (ε n) (E v))) :=
            (E.apply_symm_apply _).symm
          rw [hE, matApply_of_svd hsvd]
          congr 1; ext i; dsimp [G, γ]; field_simp [hcNorm_ne]
        change ∫ v, U (G v) ∂stdGauss d = matApply C sε
        rw [hrew]
        have hgh_int : Integrable (gaussMollifyGrad h (ε n)) (stdGauss d) :=
          Integrable.of_bound hgh_cont.aestronglyMeasurable (2 * D)
            (Filter.Eventually.of_forall (norm_gaussMollifyGrad_le (by positivity) hh_lip (hε_pos n)))
        let CL : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) :=
          LinearMap.toContinuousLinearMap
            { toFun := matApply C
              map_add' := matApply_add C
              map_smul' := fun r x => by simp [matApply_smul] }
        have hmpE : MeasurePreserving E (stdGauss d) (stdGauss d) :=
          ⟨E.continuous.measurable, stdGauss_map_linearIsometryEquiv E⟩
        rw [hmpE.integral_comp E.toHomeomorph.measurableEmbedding (fun x => matApply C (gaussMollifyGrad h (ε n) x))]
        exact CL.integral_comp_comm hgh_int
      rw [← U.inner_map_map, hUF, hUG]
    -- Identify the degree-1 Hermite sum as `(Cᵀ * gaussHessMat lε 0 * C * gaussHessMat hε 0).trace / cNorm`!
    have ha1_eq : ∑ i : Fin d, ∑ j : Fin d,
          γ j * (∫ w, F w i * w j ∂stdGauss d) * (∫ v, G v i * v j ∂stdGauss d) =
        (Cᵀ * gaussHessMat lε 0 * C * gaussHessMat hε 0).trace / cNorm := by
      rw [trace_conj_mul_svd (gaussHessMat_isHermitian lε 0) hsvd, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hF_ij : ∫ w, F w i * w j ∂stdGauss d =
          inner ℝ (U (EuclideanSpace.single i 1)) (matApply (gaussHessMat lε 0) (U (EuclideanSpace.single j 1))) := by
        rw [inner_matApply_gaussHessMat hlε_poly 0 _ _,
          gaussHessBilin_eq_integral_fderiv hlε_poly hgl_cont hgl_poly
            (hasFDerivAt_gaussMollify hl_poly (hε_pos n) (hε_le1 n)) 0 _ _]
        simp only [zero_add]
        have hmpU : MeasurePreserving U (stdGauss d) (stdGauss d) :=
          ⟨U.continuous.measurable, stdGauss_map_linearIsometryEquiv U⟩
        rw [← hmpU.integral_comp U.toHomeomorph.measurableEmbedding (fun w =>
          inner ℝ (gaussMollifyGrad l (ε n) w) (U (EuclideanSpace.single i 1)) *
            inner ℝ (U (EuclideanSpace.single j 1)) w)]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        dsimp [F]
        rw [show (U.symm (gaussMollifyGrad l (ε n) (U w))).ofLp i =
              inner ℝ (U.symm (gaussMollifyGrad l (ε n) (U w))) (EuclideanSpace.single i 1) by
                simp [EuclideanSpace.inner_single_right],
          show w.ofLp j = inner ℝ (EuclideanSpace.single j 1) w by
            simp [EuclideanSpace.inner_single_left],
          ← U.inner_map_map (U.symm _) (EuclideanSpace.single i 1), U.apply_symm_apply,
          ← U.inner_map_map (EuclideanSpace.single j 1) w]
      have hG_ij : ∫ v, G v i * v j ∂stdGauss d =
          σ i * inner ℝ (E (EuclideanSpace.single i 1)) (matApply (gaussHessMat hε 0) (E (EuclideanSpace.single j 1))) := by
        have hrew : (fun v : EuclideanSpace ℝ (Fin d) => G v i * v j) =
            fun v => σ i * (E.symm (gaussMollifyGrad h (ε n) (E v)) i * v j) := by
          funext v; dsimp [G, γ]; field_simp [hcNorm_ne]
        rw [hrew, integral_const_mul]
        congr 1
        rw [inner_matApply_gaussHessMat hhε_poly 0 _ _,
          gaussHessBilin_eq_integral_fderiv hhε_poly hgh_cont hgh_poly
            (hasFDerivAt_gaussMollify hh_poly (hε_pos n) (hε_le1 n)) 0 _ _]
        simp only [zero_add]
        have hmpE : MeasurePreserving E (stdGauss d) (stdGauss d) :=
          ⟨E.continuous.measurable, stdGauss_map_linearIsometryEquiv E⟩
        rw [← hmpE.integral_comp E.toHomeomorph.measurableEmbedding (fun v =>
          inner ℝ (gaussMollifyGrad h (ε n) v) (E (EuclideanSpace.single i 1)) *
            inner ℝ (E (EuclideanSpace.single j 1)) v)]
        refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
        dsimp only
        rw [show (E.symm (gaussMollifyGrad h (ε n) (E v))).ofLp i =
              inner ℝ (E.symm (gaussMollifyGrad h (ε n) (E v))) (EuclideanSpace.single i 1) by
                simp [EuclideanSpace.inner_single_right],
          show v.ofLp j = inner ℝ (EuclideanSpace.single j 1) v by
            simp [EuclideanSpace.inner_single_left],
          ← E.inner_map_map (E.symm _) (EuclideanSpace.single i 1), E.apply_symm_apply,
          ← E.inner_map_map (EuclideanSpace.single j 1) v]
      rw [hF_ij, hG_ij]; dsimp [γ]; ring
    rw [ha1_eq, hb0_eq] at hcm
    have htr_le : (Cᵀ * gaussHessMat lε 0 * C * gaussHessMat hε 0).trace / cNorm ≤
        8 * (N : ℝ) ^ 2 * ((B' - inner ℝ (gaussGrad lε 0) (matApply C sε)) +
          (1 / 2 : ℝ) ^ N * Kl * (cNorm * (2 * D))) :=
      le_trans (le_abs_self _) hcm
    have hmul := mul_le_mul_of_nonneg_left htr_le hcNorm_pos.le
    rw [mul_div_cancel₀ _ hcNorm_pos.ne'] at hmul
    have hB'_sub : B' - inner ℝ (gaussGrad lε 0) (matApply C sε) =
        B_val + ε n * Kl * Real.sqrt d - gaussSmooth lε 0 + (gaussHessMat lε 0).trace -
          inner ℝ (gaussGrad lε 0) (a + matApply C sε) := by
      dsimp [B']; rw [inner_add_right]; ring
    rw [hB'_sub] at hmul
    linarith
  -- Pass `n → ∞` on every term of `hstep n`!
  have htend_hess : ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ} {Kf : ℝ}, 0 ≤ Kf →
      (∀ x y, |f x - f y| ≤ Kf * ‖x - y‖) → ∀ i j : Fin d,
      Tendsto (fun n => gaussHessMat (gaussMollify f (ε n)) 0 i j) atTop (nhds (gaussHessMat f 0 i j)) := by
    intro f Kf hKf hf_lip i j
    simp only [gaussHessMat, Matrix.of_apply]
    unfold gaussHessBilin
    simp only [zero_add]
    have hf_poly := hasPolyGrowth_of_lipschitz hKf hf_lip
    obtain ⟨hfm, Cf, kf, hCf, hfb⟩ := hf_poly
    let ei : EuclideanSpace ℝ (Fin d) := EuclideanSpace.single i 1
    let ej : EuclideanSpace ℝ (Fin d) := EuclideanSpace.single j 1
    let C0 := Kf * Real.sqrt d
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (|f w| + C0) * |inner ℝ ei w * inner ℝ ej w - inner ℝ ei ej|) (stdGauss d) := by
      refine Integrable.mono' ((integrable_pow_one_add_norm d (kf + 2)).const_mul ((Cf + C0) * (2 * ‖ei‖ * ‖ej‖)))
        (((continuous_abs.measurable.comp hfm).add measurable_const).mul
          (continuous_abs.measurable.comp (((innerSL ℝ ei).continuous.mul (innerSL ℝ ej).continuous).sub continuous_const).measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
      have h1 : |f w| + C0 ≤ (Cf + C0) * (1 + ‖w‖) ^ kf := by
        have hge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kf := one_le_pow₀ (by linarith [norm_nonneg w])
        have hC0 : 0 ≤ C0 := by positivity
        nlinarith [hfb w]
      have h2 : |inner ℝ ei w * inner ℝ ej w - inner ℝ ei ej| ≤ (2 * ‖ei‖ * ‖ej‖) * (1 + ‖w‖) ^ 2 := by
        calc _ ≤ |inner ℝ ei w * inner ℝ ej w| + |inner ℝ ei ej| := abs_sub _ _
          _ ≤ (‖ei‖ * ‖w‖) * (‖ej‖ * ‖w‖) + ‖ei‖ * ‖ej‖ := by
              rw [abs_mul]; exact add_le_add (mul_le_mul (abs_real_inner_le_norm ei w)
                (abs_real_inner_le_norm ej w) (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm ei ej)
          _ ≤ (2 * ‖ei‖ * ‖ej‖) * (1 + ‖w‖) ^ 2 := by
              have : 0 ≤ ‖ei‖ * ‖ej‖ := by positivity
              nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
      rw [pow_add]; linarith [mul_le_mul h1 h2 (abs_nonneg _) (by positivity)]
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (|f w| + C0) * |inner ℝ ei w * inner ℝ ej w - inner ℝ ei ej|)
      (fun n => ((hasPolyGrowth_of_lipschitz hKf (gaussMollify_lipschitz hKf hf_lip (hε_pos n) (hε_le1 n))).1.mul
        (((innerSL ℝ ei).continuous.mul (innerSL ℝ ej).continuous).sub continuous_const).measurable).aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul]
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have h1 := gaussMollify_unif_dist hKf hf_lip (hε_pos n) (hε_le1 n) w
        have h2 : |gaussMollify f (ε n) w| ≤ |f w| + ε n * C0 := by
          dsimp [C0]; linarith [abs_sub_abs_le_abs_sub (gaussMollify f (ε n) w) (f w)]
        have hC0 : 0 ≤ C0 := by positivity
        nlinarith [hε_le1 n])
      (Filter.Eventually.of_forall fun w => by
        have hlim : Tendsto (fun n => gaussMollify f (ε n) w) atTop (nhds (f w)) := by
          rw [Metric.tendsto_atTop]; intro δ hδ
          obtain ⟨M0, hM0⟩ := exists_nat_gt (C0 / δ)
          refine ⟨M0, fun n hn' => ?_⟩
          rw [Real.dist_eq]
          refine lt_of_le_of_lt (gaussMollify_unif_dist hKf hf_lip (hε_pos n) (hε_le1 n) w) ?_
          have h1 : (M0 : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hδ).mp h2
          dsimp [ε, C0]; rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]; linarith
        exact hlim.mul_const _)
  have hU_eq : gaussHessMat h 0 = supportCovMat S hS := by
    ext i j
    have hprop := (supportCovMat_properties S hS).2.2.2 (EuclideanSpace.single i 1) (EuclideanSpace.single j 1)
    have heval : inner ℝ (EuclideanSpace.single i (1 : ℝ)) (matApply (supportCovMat S hS) (EuclideanSpace.single j 1)) =
        supportCovMat S hS i j := by
      rw [EuclideanSpace.inner_single_left, starRingEnd_apply, star_trivial, one_mul, matApply_apply]
      rw [Finset.sum_eq_single j]
      · simp
      · intro k _ hkj; simp [hkj]
      · intro h; exact absurd (Finset.mem_univ j) h
    rw [heval] at hprop
    simpa [gaussHessMat, Matrix.of_apply] using hprop.symm
  have htend_lhs : Tendsto (fun n => (Cᵀ * gaussHessMat (gaussMollify l (ε n)) 0 * C *
        gaussHessMat (gaussMollify h (ε n)) 0).trace) atTop
      (nhds (Cᵀ * gaussHessMat l 0 * C * supportCovMat S hS).trace) := by
    rw [← hU_eq]
    simp_rw [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
    refine tendsto_finsetSum Finset.univ fun i _ => tendsto_finsetSum Finset.univ fun k _ => ?_
    refine Tendsto.mul ?_ (htend_hess (by positivity) hh_lip k i)
    refine tendsto_finsetSum Finset.univ fun p _ => Tendsto.mul ?_ tendsto_const_nhds
    refine tendsto_finsetSum Finset.univ fun q _ => Tendsto.mul tendsto_const_nhds (htend_hess hKl hl_lip q p)
  have htend_sm : Tendsto (fun n => gaussSmooth (gaussMollify l (ε n)) 0) atTop (nhds (gaussSmooth l 0)) := by
    rw [Metric.tendsto_atTop]; intro δ hδ
    let C0 := Kl * Real.sqrt d
    obtain ⟨M0, hM0⟩ := exists_nat_gt (C0 / δ)
    refine ⟨M0, fun n hn' => ?_⟩
    rw [Real.dist_eq]; dsimp [gaussSmooth]; simp only [zero_add]
    have h1 : Integrable (gaussMollify l (ε n)) (stdGauss d) := by
      simpa using integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hKl (gaussMollify_lipschitz hKl hl_lip (hε_pos n) (hε_le1 n))) 0
    have h2 : Integrable l (stdGauss d) := by simpa using integrable_hasPolyGrowth_shift hl_poly 0
    rw [← integral_sub h1 h2]
    calc |∫ w, (gaussMollify l (ε n) w - l w) ∂stdGauss d|
        ≤ ∫ w, |gaussMollify l (ε n) w - l w| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ _w, (ε n * C0) ∂stdGauss d := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
          (integrable_const _) (Filter.Eventually.of_forall fun w => by
            have := gaussMollify_unif_dist hKl hl_lip (hε_pos n) (hε_le1 n) w; dsimp [C0]; linarith)
      _ = ε n * C0 := by rw [integral_const, probReal_univ, one_smul]
      _ < δ := by
          have ha : (M0 : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have hb : C0 / δ < (n : ℝ) + 1 := by linarith
          have hc := (div_lt_iff₀ hδ).mp hb
          dsimp [ε]; rw [inv_mul_lt_iff₀ (by positivity)]; linarith
  have htend_tr : Tendsto (fun n => (gaussHessMat (gaussMollify l (ε n)) 0).trace) atTop
      (nhds (gaussHessMat l 0).trace) := by
    simp_rw [Matrix.trace, Matrix.diag_apply]
    exact tendsto_finsetSum Finset.univ fun i _ => htend_hess hKl hl_lip i i
  have htend_grad : Tendsto (fun n => gaussGrad (gaussMollify l (ε n)) 0) atTop (nhds (gaussGrad l 0)) := by
    refine ((PiLp.continuous_toLp 2 (fun _ : Fin d => ℝ)).tendsto _).comp (tendsto_pi_nhds.mpr fun i => ?_)
    change Tendsto (fun n => gaussGrad (gaussMollify l (ε n)) 0 i) atTop (nhds (gaussGrad l 0 i))
    have hrew : ∀ (f : EuclideanSpace ℝ (Fin d) → ℝ), HasPolyGrowth f →
        gaussGrad f 0 i = ∫ w, f w * w i ∂stdGauss d := fun f hf => by
      rw [show gaussGrad f 0 i = inner ℝ (gaussGrad f 0) (EuclideanSpace.single i 1) by
        simp [EuclideanSpace.inner_single_right]]
      dsimp [gaussGrad]; simp only [zero_add]
      rw [real_inner_comm (EuclideanSpace.single i (1 : ℝ))]
      change innerSL ℝ (EuclideanSpace.single i (1 : ℝ)) _ = _
      rw [← (innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).integral_comp_comm (by simpa using integrable_hasPolyGrowth_smul_id hf 0)]
      exact integral_congr_ae (Filter.Eventually.of_forall fun w => by
        simp [innerSL_apply_apply, EuclideanSpace.inner_single_left])
    simp_rw [hrew _ (hasPolyGrowth_of_lipschitz hKl (gaussMollify_lipschitz hKl hl_lip (hε_pos _) (hε_le1 _))),
      hrew l hl_poly]
    obtain ⟨hlm, Cl, kl, hCl, hlb⟩ := hl_poly
    let C0 := Kl * Real.sqrt d
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (|l w| + C0) * |w i|) (stdGauss d) := by
      refine Integrable.mono' ((integrable_pow_one_add_norm d (kl + 1)).const_mul (Cl + C0))
        (((continuous_abs.measurable.comp hlm).add measurable_const).mul
          (continuous_abs.measurable.comp (EuclideanSpace.proj i).continuous.measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
      have h1 : |l w| + C0 ≤ (Cl + C0) * (1 + ‖w‖) ^ kl := by
        have hge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kl := one_le_pow₀ (by linarith [norm_nonneg w])
        have hC0 : 0 ≤ C0 := by positivity
        nlinarith [hlb w]
      have h2 : |w i| ≤ 1 + ‖w‖ := by
        have : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
        linarith
      rw [pow_add, pow_one]; linarith [mul_le_mul h1 h2 (abs_nonneg _) (by positivity)]
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (|l w| + C0) * |w i|)
      (fun n => ((hasPolyGrowth_of_lipschitz hKl (gaussMollify_lipschitz hKl hl_lip (hε_pos n) (hε_le1 n))).1.mul
        (EuclideanSpace.proj i).continuous.measurable).aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul]
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have h1 := gaussMollify_unif_dist hKl hl_lip (hε_pos n) (hε_le1 n) w
        have h2 : |gaussMollify l (ε n) w| ≤ |l w| + ε n * C0 := by
          dsimp [C0]; linarith [abs_sub_abs_le_abs_sub (gaussMollify l (ε n) w) (l w)]
        have hC0 : 0 ≤ C0 := by positivity
        nlinarith [hε_le1 n])
      (Filter.Eventually.of_forall fun w => by
        have hlim : Tendsto (fun n => gaussMollify l (ε n) w) atTop (nhds (l w)) := by
          rw [Metric.tendsto_atTop]; intro δ hδ
          obtain ⟨M0, hM0⟩ := exists_nat_gt (C0 / δ)
          refine ⟨M0, fun n hn' => ?_⟩
          rw [Real.dist_eq]
          refine lt_of_le_of_lt (gaussMollify_unif_dist hKl hl_lip (hε_pos n) (hε_le1 n) w) ?_
          have h1 : (M0 : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hδ).mp h2
          dsimp [ε, C0]; rw [mul_assoc, inv_mul_lt_iff₀ (by positivity)]; linarith
        exact hlim.mul_const _)
  have htend_s : Tendsto (fun n => ∫ v, gaussMollifyGrad h (ε n) v ∂stdGauss d) atTop
      (nhds (∫ v, finsetArgmax S hS v ∂stdGauss d)) :=
    tendsto_integral_gaussMollifyGrad_suppFunc S hS hD hS_bd
  have htend_rhs : Tendsto (fun n =>
        8 * (N : ℝ) ^ 2 * cNorm *
          ((B_val + ε n * Kl * Real.sqrt d - gaussSmooth (gaussMollify l (ε n)) 0 +
              (gaussHessMat (gaussMollify l (ε n)) 0).trace -
              inner ℝ (gaussGrad (gaussMollify l (ε n)) 0)
                (a + matApply C (∫ v, gaussMollifyGrad h (ε n) v ∂stdGauss d))) +
            (1 / 2 : ℝ) ^ N * cNorm * Kl * (2 * D))) atTop
      (nhds (8 * (N : ℝ) ^ 2 * cNorm *
          ((B_val - gaussSmooth l 0 + (gaussHessMat l 0).trace -
              inner ℝ (gaussGrad l 0) (a + matApply C (∫ v, finsetArgmax S hS v ∂stdGauss d))) +
            (1 / 2 : ℝ) ^ N * cNorm * Kl * (2 * D)))) := by
    have hε_zero : Tendsto ε atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    have hC_cont : Continuous (matApply C) := by
      let CL : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) :=
        LinearMap.toContinuousLinearMap
          { toFun := matApply C
            map_add' := matApply_add C
            map_smul' := fun r x => by simp [matApply_smul] }
      exact CL.continuous
    have hinner_lim : Tendsto (fun n => inner ℝ (gaussGrad (gaussMollify l (ε n)) 0)
        (a + matApply C (∫ v, gaussMollifyGrad h (ε n) v ∂stdGauss d))) atTop
        (nhds (inner ℝ (gaussGrad l 0) (a + matApply C (∫ v, finsetArgmax S hS v ∂stdGauss d)))) :=
      htend_grad.inner (tendsto_const_nhds.add (hC_cont.continuousAt.tendsto.comp htend_s))
    have hB_lim : Tendsto (fun n => B_val + ε n * Kl * Real.sqrt d) atTop (nhds B_val) := by
      simpa using tendsto_const_nhds.add ((hε_zero.mul_const Kl).mul_const (Real.sqrt d))
    exact ((((hB_lim.sub htend_sm).add htend_tr).sub hinner_lim).add tendsto_const_nhds).const_mul _
  exact le_of_tendsto_of_tendsto htend_lhs htend_rhs (Filter.Eventually.of_forall hstep)

end WidthDerivIneq

end ML2BCO

