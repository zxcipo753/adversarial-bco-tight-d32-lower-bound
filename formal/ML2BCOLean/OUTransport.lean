module

public import ML2BCOLean.GaussianTools

/-!
# Angle-Reparameterized Kim–Milman Reverse OU Deterministic Transport Map

This module implements the reverse Ornstein–Uhlenbeck transport map used in Section 7.1 of
`main.tex` (lines 1473–1495) to couple any Gaussian density ratio `q ∈ [1/2, 3/2]` to `stdGauss d`
with dimension-free Euclidean displacement `≤ π / 2`.

By reparameterizing the OU flow by angle `θ = arccos(e^{-t}) ∈ [0, π / 2]`:
- `ouQ q θ x := ∫ w, q (cos θ • x + sin θ • w) ∂stdGauss d`
- `ouG q θ x := ∫ w, (q (cos θ • x + sin θ • w) - 1) • w ∂stdGauss d`
- `ouW q θ x := -(ouQ q θ x)⁻¹ • ouG q θ x`

the velocity field `ouW` has no singularity at `θ = 0` or `θ = π / 2`, satisfies `‖ouW q θ x‖ ≤ 1`
everywhere (dimension-free), and is uniformly `(4 K)`-Lipschitz in `x` across `[0, π / 2]`
whenever `q` is `K`-Lipschitz.

Main exports:
1. `IsOUDensity q K`: predicate `0 ≤ K`, `1/2 ≤ q ≤ 3/2`, `∫ q dγ = 1`, `K`-Lipschitz.
2. `ouTransportMap q x`: deterministic measurable limit of forward Euler on `[0, π / 2]`.
3. `ouTransportMap_disp`: pointwise displacement `‖ouTransportMap q x - x‖ ≤ π / 2`.
4. `ouTransportMap_pushforward`: exact law
   `((stdGauss d).withDensity (fun x => ENNReal.ofReal (q x))).map (ouTransportMap q) = stdGauss d`.
5. `measurable_ouTransportMap_joint`: joint measurability in `(param, x)`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal

namespace ML2BCO

variable {d : ℕ}

/-! ### Part 1: 2D Orthogonal Rotation Invariance of `(stdGauss d).prod (stdGauss d)` -/

section RotInvariance

private noncomputable def pairToSum (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin (d + d)) :=
  (EuclideanSpace.equiv (Fin (d + d)) ℝ).symm (Fin.addCases (fun i => p.1 i) (fun j => p.2 j))

private noncomputable def sumToPair (z : EuclideanSpace ℝ (Fin (d + d))) :
    EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) :=
  ((EuclideanSpace.equiv (Fin d) ℝ).symm (fun i => z (Fin.castAdd d i)),
   (EuclideanSpace.equiv (Fin d) ℝ).symm (fun j => z (Fin.natAdd d j)))

private lemma sumToPair_pairToSum (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) :
    sumToPair (pairToSum p) = p := by
  ext i
  · simp [sumToPair, pairToSum]
  · change Fin.addCases (fun k => p.1 k) (fun j => p.2 j) (Fin.natAdd d i) = p.2 i
    exact Fin.addCases_right i

private lemma continuous_pairToSum : Continuous (pairToSum (d := d)) := by
  unfold pairToSum
  refine (EuclideanSpace.equiv (Fin (d + d)) ℝ).symm.continuous.comp (continuous_pi fun k => ?_)
  refine Fin.addCases (fun i => ?_) (fun j => ?_) k
  · simp only [Fin.addCases_left]
    exact (EuclideanSpace.proj i).continuous.comp continuous_fst
  · simp only [Fin.addCases_right]
    exact (EuclideanSpace.proj j).continuous.comp continuous_snd

private lemma continuous_sumToPair : Continuous (sumToPair (d := d)) := by
  unfold sumToPair
  refine Continuous.prodMk ?_ ?_
  · exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp
      (continuous_pi fun i => (EuclideanSpace.proj (Fin.castAdd d i)).continuous)
  · exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp
      (continuous_pi fun j => (EuclideanSpace.proj (Fin.natAdd d j)).continuous)

private lemma inner_pairToSum (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d))
    (t : EuclideanSpace ℝ (Fin (d + d))) :
    inner ℝ (pairToSum p) t =
      inner ℝ p.1 (sumToPair t).1 + inner ℝ p.2 (sumToPair t).2 := by
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial]
  rw [Fin.sum_univ_add]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => by simp [pairToSum, sumToPair]
  · refine Finset.sum_congr rfl fun j _ => ?_
    have h1 : (pairToSum p) (Fin.natAdd d j) = p.2 j := by
      change Fin.addCases (fun i => p.1 i) (fun k => p.2 k) (Fin.natAdd d j) = p.2 j
      exact Fin.addCases_right j
    have h2 : (sumToPair t).2 j = t (Fin.natAdd d j) := rfl
    rw [h1, h2]

private lemma norm_sq_sumToPair (t : EuclideanSpace ℝ (Fin (d + d))) :
    ‖t‖ ^ 2 = ‖(sumToPair t).1‖ ^ 2 + ‖(sumToPair t).2‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
  rw [Fin.sum_univ_add]
  rfl

private lemma stdGauss_prod_map_pairToSum :
    ((stdGauss d).prod (stdGauss d)).map pairToSum = stdGauss (d + d) := by
  have hmeas : Measurable (pairToSum (d := d)) := continuous_pairToSum.measurable
  have hprob : IsProbabilityMeasure (((stdGauss d).prod (stdGauss d)).map pairToSum) :=
    ⟨by rw [Measure.map_apply hmeas MeasurableSet.univ]; simp⟩
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_stdGaussian, charFun_apply]
  have hcont_exp : Continuous (fun x : EuclideanSpace ℝ (Fin (d + d)) =>
      Complex.exp (↑(inner ℝ x t) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp ((innerSL ℝ).flip t).continuous).mul continuous_const)
  rw [MeasureTheory.integral_map hmeas.aemeasurable hcont_exp.aestronglyMeasurable]
  have hsplit : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      Complex.exp (↑(inner ℝ (pairToSum p) t) * Complex.I)) =
      fun p => Complex.exp (↑(inner ℝ p.1 (sumToPair t).1) * Complex.I) *
        Complex.exp (↑(inner ℝ p.2 (sumToPair t).2) * Complex.I) := by
    ext p
    rw [inner_pairToSum, ← Complex.exp_add]
    push_cast; ring_nf
  rw [hsplit, MeasureTheory.integral_prod_mul
    (f := fun x => Complex.exp (↑(inner ℝ x (sumToPair t).1) * Complex.I))
    (g := fun y => Complex.exp (↑(inner ℝ y (sumToPair t).2) * Complex.I))]
  have h1 := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (sumToPair t).1
  have h2 := charFun_stdGaussian (E := EuclideanSpace ℝ (Fin d)) (sumToPair t).2
  rw [charFun_apply] at h1 h2
  rw [h1, h2, ← Complex.exp_add]
  have hnorm : ((‖t‖ : ℂ) ^ 2) = (‖(sumToPair t).1‖ : ℂ) ^ 2 + (‖(sumToPair t).2‖ : ℂ) ^ 2 := by
    exact_mod_cast norm_sq_sumToPair t
  rw [hnorm]; congr 1; ring

/-- 2D block rotation on `ℝ^d × ℝ^d`: `(u, v) ↦ (cos θ • u - sin θ • v, sin θ • u + cos θ • v)`. -/
noncomputable def rot2 (θ : ℝ) (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) :=
  (Real.cos θ • p.1 - Real.sin θ • p.2, Real.sin θ • p.1 + Real.cos θ • p.2)

private lemma continuous_rot2 (θ : ℝ) : Continuous (rot2 (d := d) θ) :=
  ((continuous_const_smul (Real.cos θ)).comp continuous_fst |>.sub
    ((continuous_const_smul (Real.sin θ)).comp continuous_snd)).prodMk
  ((continuous_const_smul (Real.sin θ)).comp continuous_fst |>.add
    ((continuous_const_smul (Real.cos θ)).comp continuous_snd))

private lemma pairToSum_castAdd (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) (i : Fin d) :
    (pairToSum p).ofLp (Fin.castAdd d i) = p.1.ofLp i := by
  change Fin.addCases (fun j => p.1.ofLp j) (fun j => p.2.ofLp j) (Fin.castAdd d i) = p.1.ofLp i
  exact Fin.addCases_left i

private lemma pairToSum_natAdd (p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) (j : Fin d) :
    (pairToSum p).ofLp (Fin.natAdd d j) = p.2.ofLp j := by
  change Fin.addCases (fun i => p.1.ofLp i) (fun i => p.2.ofLp i) (Fin.natAdd d j) = p.2.ofLp j
  exact Fin.addCases_right j

private lemma sumToPair_fst (z : EuclideanSpace ℝ (Fin (d + d))) (i : Fin d) :
    (sumToPair z).1.ofLp i = z.ofLp (Fin.castAdd d i) := rfl

private lemma sumToPair_snd (z : EuclideanSpace ℝ (Fin (d + d))) (j : Fin d) :
    (sumToPair z).2.ofLp j = z.ofLp (Fin.natAdd d j) := rfl

private noncomputable def rot2SumLIE (θ : ℝ) :
    EuclideanSpace ℝ (Fin (d + d)) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin (d + d)) :=
  { toLinearEquiv :=
      { toFun := fun z => pairToSum (rot2 θ (sumToPair z))
        invFun := fun z => pairToSum (rot2 (-θ) (sumToPair z))
        map_add' := fun z₁ z₂ => by
          ext k
          refine Fin.addCases (fun i => ?_) (fun j => ?_) k
          · simp only [PiLp.add_apply, pairToSum_castAdd, rot2, PiLp.sub_apply, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd]
            ring
          · simp only [PiLp.add_apply, pairToSum_natAdd, rot2, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd]
            ring
        map_smul' := fun r z => by
          ext k
          refine Fin.addCases (fun i => ?_) (fun j => ?_) k
          · simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply, pairToSum_castAdd, rot2,
              PiLp.sub_apply, sumToPair_fst, sumToPair_snd]
            ring
          · simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply, pairToSum_natAdd, rot2,
              PiLp.add_apply, sumToPair_fst, sumToPair_snd]
            ring
        left_inv := fun z => by
          ext k
          refine Fin.addCases (fun i => ?_) (fun j => ?_) k
          · simp only [pairToSum_castAdd, rot2, PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd, pairToSum_natAdd, Real.cos_neg, Real.sin_neg]
            have hcs := Real.cos_sq_add_sin_sq θ
            linear_combination z.ofLp (Fin.castAdd d i) * hcs
          · simp only [pairToSum_natAdd, rot2, PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd, pairToSum_castAdd, Real.cos_neg, Real.sin_neg]
            have hcs := Real.cos_sq_add_sin_sq θ
            linear_combination z.ofLp (Fin.natAdd d j) * hcs
        right_inv := fun z => by
          ext k
          refine Fin.addCases (fun i => ?_) (fun j => ?_) k
          · simp only [pairToSum_castAdd, rot2, PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd, pairToSum_natAdd, Real.cos_neg, Real.sin_neg]
            have hcs := Real.cos_sq_add_sin_sq θ
            linear_combination z.ofLp (Fin.castAdd d i) * hcs
          · simp only [pairToSum_natAdd, rot2, PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply,
              smul_eq_mul, sumToPair_fst, sumToPair_snd, pairToSum_castAdd, Real.cos_neg, Real.sin_neg]
            have hcs := Real.cos_sq_add_sin_sq θ
            linear_combination z.ofLp (Fin.natAdd d j) * hcs }
    norm_map' := fun z => by
      have hsq : ‖pairToSum (rot2 θ (sumToPair z))‖ ^ 2 = ‖z‖ ^ 2 := by
        simp only [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
        rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hl1 : (pairToSum (rot2 θ (sumToPair z))).ofLp (Fin.castAdd d i) =
            Real.cos θ * z.ofLp (Fin.castAdd d i) - Real.sin θ * z.ofLp (Fin.natAdd d i) := by
          simp only [pairToSum_castAdd, rot2, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul,
            sumToPair_fst, sumToPair_snd]
        have hr1 : (pairToSum (rot2 θ (sumToPair z))).ofLp (Fin.natAdd d i) =
            Real.sin θ * z.ofLp (Fin.castAdd d i) + Real.cos θ * z.ofLp (Fin.natAdd d i) := by
          simp only [pairToSum_natAdd, rot2, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul,
            sumToPair_fst, sumToPair_snd]
        rw [hl1, hr1]
        have hcs := Real.cos_sq_add_sin_sq θ
        nlinarith only [hcs]
      have := congrArg Real.sqrt hsq
      rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this }

/-- Block rotation `(u, v) ↦ (cos θ • u - sin θ • v, sin θ • u + cos θ • v)` preserves
`(stdGauss d).prod (stdGauss d)`. -/
theorem stdGauss_prod_rot_invariant (θ : ℝ) :
    ((stdGauss d).prod (stdGauss d)).map (rot2 θ) = (stdGauss d).prod (stdGauss d) := by
  have h1 : ((stdGauss d).prod (stdGauss d)).map (rot2 θ) =
      (((stdGauss d).prod (stdGauss d)).map pairToSum).map (sumToPair ∘ (rot2SumLIE θ)) := by
    rw [Measure.map_map (continuous_sumToPair.comp (rot2SumLIE θ).continuous).measurable
      continuous_pairToSum.measurable]
    congr 1; funext p
    change rot2 θ p = sumToPair (pairToSum (rot2 θ (sumToPair (pairToSum p))))
    rw [sumToPair_pairToSum, sumToPair_pairToSum]
  rw [h1, stdGauss_prod_map_pairToSum, ← Measure.map_map continuous_sumToPair.measurable
    (rot2SumLIE θ).continuous.measurable, stdGauss_map_linearIsometryEquiv (rot2SumLIE θ),
    ← stdGauss_prod_map_pairToSum, Measure.map_map continuous_sumToPair.measurable
      continuous_pairToSum.measurable]
  have hid : sumToPair ∘ (pairToSum (d := d)) = id := funext sumToPair_pairToSum
  rw [hid, Measure.map_id]

end RotInvariance

/-! ### Part 2: Angle-Reparameterized OU Density Ratio, Drift, and Uniform Bounds -/

section OUFields

/-- Regularity predicate for a bounded Lipschitz density ratio `q ∈ [1/2, 3/2]` relative to `stdGauss d`. -/
def IsOUDensity (q : EuclideanSpace ℝ (Fin d) → ℝ) (K : ℝ) : Prop :=
  0 ≤ K ∧ (∀ x, 1 / 2 ≤ q x ∧ q x ≤ 3 / 2) ∧ (∫ x, q x ∂stdGauss d = 1) ∧
    (∀ x y, |q x - q y| ≤ K * ‖x - y‖)

/-- Angle-reparameterized OU density `Q(θ, x) = E[q(cos θ • x + sin θ • W)]`. -/
noncomputable def ouQ (q : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, q (Real.cos θ • x + Real.sin θ • w) ∂stdGauss d

/-- Angle-reparameterized OU score numerator `G(θ, x) = E[(q(cos θ • x + sin θ • W) - 1) • W]`. -/
noncomputable def ouG (q : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  ∫ w, (q (Real.cos θ • x + Real.sin θ • w) - 1) • w ∂stdGauss d

/-- Angle-reparameterized Kim–Milman reverse OU velocity field `W(θ, x) = -Q(θ, x)⁻¹ • G(θ, x)`. -/
noncomputable def ouW (q : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  -(ouQ q θ x)⁻¹ • ouG q θ x

lemma IsOUDensity.continuous {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K) :
    Continuous q := by
  rw [Metric.continuous_iff]; intro x ε hε
  have hK := hq.1
  refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq]; rw [dist_eq_norm] at hy
  calc |q y - q x| ≤ K * ‖y - x‖ := hq.2.2.2 y x
    _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
    _ < (K + 1) * (ε / (K + 1)) := mul_lt_mul_of_pos_left hy (by linarith [hq.1])
    _ = ε := mul_div_cancel₀ ε (by linarith [hq.1])

lemma IsOUDensity.integrable_comp {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => q (Real.cos θ • x + Real.sin θ • w)) (stdGauss d) := by
  refine Integrable.mono' (integrable_const (3 / 2 : ℝ))
    (hq.continuous.comp (continuous_const.add (continuous_const_smul (Real.sin θ)))).aestronglyMeasurable ?_
  filter_upwards with w
  have hqw := hq.2.1 (Real.cos θ • x + Real.sin θ • w)
  rw [Real.norm_eq_abs, abs_of_nonneg (by linarith [hqw.1])]
  exact hqw.2

lemma IsOUDensity.integrable_ouG {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => (q (Real.cos θ • x + Real.sin θ • w) - 1) • w) (stdGauss d) := by
  refine Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (1 / 2 : ℝ))
    (((hq.continuous.comp (continuous_const.add (continuous_const_smul (Real.sin θ)))).sub
      continuous_const).smul continuous_id).aestronglyMeasurable ?_
  filter_upwards with w
  rw [norm_smul, Real.norm_eq_abs, pow_one]
  have hqw := hq.2.1 (Real.cos θ • x + Real.sin θ • w)
  have h1 : |q (Real.cos θ • x + Real.sin θ • w) - 1| ≤ 1 / 2 :=
    abs_le.mpr ⟨by linarith [hqw.1], by linarith [hqw.2]⟩
  calc |q (Real.cos θ • x + Real.sin θ • w) - 1| * ‖w‖
      ≤ (1 / 2 : ℝ) * ‖w‖ := mul_le_mul_of_nonneg_right h1 (norm_nonneg w)
    _ ≤ (1 / 2 : ℝ) * (1 + ‖w‖) := by linarith

private lemma integrable_abs_inner_stdGauss (u : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => |inner ℝ u w|) (stdGauss d) := by
  refine Integrable.mono' ((stdGauss_integrable_norm_pow d 1).const_mul ‖u‖)
    ((innerSL ℝ u).continuous.abs).aestronglyMeasurable ?_
  filter_upwards with w
  simpa [pow_one, Real.norm_eq_abs, abs_abs] using abs_real_inner_le_norm u w

private lemma integrable_norm_mul_abs_inner_stdGauss (u : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => ‖w‖ * |inner ℝ u w|) (stdGauss d) := by
  refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul ‖u‖)
    (continuous_norm.mul (innerSL ℝ u).continuous.abs).aestronglyMeasurable ?_
  filter_upwards with w
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (norm_nonneg w) (abs_nonneg _))]
  have h1 := abs_real_inner_le_norm u w
  have h2 : ‖w‖ * |inner ℝ u w| ≤ ‖w‖ * (‖u‖ * ‖w‖) := mul_le_mul_of_nonneg_left h1 (norm_nonneg w)
  linarith [show ‖w‖ * (‖u‖ * ‖w‖) = ‖u‖ * ‖w‖ ^ 2 by ring]

private lemma integral_norm_mul_abs_inner_le {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) :
    ∫ w, ‖w‖ * |inner ℝ u w| ∂stdGauss d ≤ Real.sqrt d := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · have hz : ∀ w : EuclideanSpace ℝ (Fin 0), ‖w‖ * |inner ℝ u w| = 0 := fun w => by
      have : w = 0 := Subsingleton.elim w 0; simp [this]
    simp [hz]
  · have hsd : 0 < Real.sqrt d := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
    have hint_in2 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ u w) ^ 2) (stdGauss d) := by
      have hcont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => (inner ℝ u w) ^ 2) :=
        (innerSL ℝ u).continuous.pow 2
      refine Integrable.mono' ((stdGauss_integrable_norm_pow d 2).const_mul (‖u‖ ^ 2)) hcont.aestronglyMeasurable ?_
      filter_upwards with w
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      have h1 := abs_real_inner_le_norm u w
      have h2 : (inner ℝ u w) ^ 2 = |inner ℝ u w| ^ 2 := (sq_abs _).symm
      rw [h2]; nlinarith [abs_nonneg (inner ℝ u w), norm_nonneg u, norm_nonneg w]
    have hint_rhs : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (1 / (2 * Real.sqrt d)) * ‖w‖ ^ 2 + (Real.sqrt d / 2) * (inner ℝ u w) ^ 2) (stdGauss d) :=
      ((stdGauss_integrable_norm_pow d 2).const_mul _).add (hint_in2.const_mul _)
    have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
        ‖w‖ * |inner ℝ u w| ≤ (1 / (2 * Real.sqrt d)) * ‖w‖ ^ 2 + (Real.sqrt d / 2) * (inner ℝ u w) ^ 2 := fun w => by
      have hsq : 0 ≤ (‖w‖ / Real.sqrt (2 * Real.sqrt d) - Real.sqrt (Real.sqrt d / 2) * |inner ℝ u w|) ^ 2 := sq_nonneg _
      have ha : (‖w‖ / Real.sqrt (2 * Real.sqrt d)) ^ 2 = (1 / (2 * Real.sqrt d)) * ‖w‖ ^ 2 := by
        rw [div_pow, Real.sq_sqrt (by positivity)]; ring
      have hb : (Real.sqrt (Real.sqrt d / 2) * |inner ℝ u w|) ^ 2 = (Real.sqrt d / 2) * (inner ℝ u w) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (by positivity), sq_abs]
      have hab : 2 * (‖w‖ / Real.sqrt (2 * Real.sqrt d)) * (Real.sqrt (Real.sqrt d / 2) * |inner ℝ u w|) =
          ‖w‖ * |inner ℝ u w| := by
        have hc : Real.sqrt (Real.sqrt d / 2) / Real.sqrt (2 * Real.sqrt d) = 1 / 2 := by
          rw [← Real.sqrt_div (by positivity),
            show (Real.sqrt d / 2) / (2 * Real.sqrt d) = 1 / 4 by field_simp [hsd.ne']; ring]
          rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
        calc 2 * (‖w‖ / Real.sqrt (2 * Real.sqrt d)) * (Real.sqrt (Real.sqrt d / 2) * |inner ℝ u w|)
            = 2 * (Real.sqrt (Real.sqrt d / 2) / Real.sqrt (2 * Real.sqrt d)) * (‖w‖ * |inner ℝ u w|) := by ring
          _ = 2 * (1 / 2) * (‖w‖ * |inner ℝ u w|) := by rw [hc]
          _ = ‖w‖ * |inner ℝ u w| := by ring
      nlinarith only [hsq, ha, hb, hab]
    have hle := integral_mono (integrable_norm_mul_abs_inner_stdGauss u) hint_rhs hpt
    have hi1 : ∫ w : EuclideanSpace ℝ (Fin d), (1 / (2 * Real.sqrt d)) * ‖w‖ ^ 2 ∂stdGauss d = Real.sqrt d / 2 := by
      rw [integral_const_mul, stdGauss_integral_norm_sq d, one_div_mul_eq_div,
        div_eq_div_iff (by positivity) (by norm_num)]
      nlinarith [Real.sq_sqrt (Nat.cast_nonneg d)]
    have hi2 : ∫ w : EuclideanSpace ℝ (Fin d), (Real.sqrt d / 2) * (inner ℝ u w) ^ 2 ∂stdGauss d ≤ Real.sqrt d / 2 := by
      rw [integral_const_mul, stdGauss_integral_inner_sq u]
      have hu2 : ‖u‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg u, hu]
      nlinarith only [hsd, hu2]
    rw [integral_add ((stdGauss_integrable_norm_pow d 2).const_mul _) (hint_in2.const_mul _)] at hle
    linarith only [hle, hi1, hi2]

lemma ouQ_bounds {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    1 / 2 ≤ ouQ q θ x ∧ ouQ q θ x ≤ 3 / 2 := by
  have hint := hq.integrable_comp θ x
  constructor
  · calc (1 / 2 : ℝ) = ∫ _w, (1 / 2 : ℝ) ∂stdGauss d := by simp
      _ ≤ ouQ q θ x := integral_mono (integrable_const _) hint fun w => (hq.2.1 _).1
  · calc ouQ q θ x ≤ ∫ _w, (3 / 2 : ℝ) ∂stdGauss d := integral_mono hint (integrable_const _) fun w => (hq.2.1 _).2
      _ = 3 / 2 := by simp

lemma ouQ_zero (q : EuclideanSpace ℝ (Fin d) → ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ouQ q 0 x = q x := by
  unfold ouQ; simp

lemma ouQ_pi_div_two {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (x : EuclideanSpace ℝ (Fin d)) :
    ouQ q (Real.pi / 2) x = 1 := by
  unfold ouQ
  simp only [Real.cos_pi_div_two, Real.sin_pi_div_two, zero_smul, one_smul, zero_add]
  exact hq.2.2.1

private lemma norm_le_of_inner_unit (v : EuclideanSpace ℝ (Fin d)) {M : ℝ} (hM : 0 ≤ M)
    (h : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 → |inner ℝ v u| ≤ M) : ‖v‖ ≤ M := by
  by_cases hv : v = 0
  · simp [hv, hM]
  · have hvpos : 0 < ‖v‖ := norm_pos_iff.mpr hv
    have hu : ‖(‖v‖⁻¹) • v‖ ≤ 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvpos), inv_mul_cancel₀ hvpos.ne']
    have h1 := h ((‖v‖⁻¹) • v) hu
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, inv_mul_eq_div, sq,
      mul_div_cancel_left₀ _ hvpos.ne', abs_of_pos hvpos] at h1
    exact h1

lemma ouG_norm_le {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouG q θ x‖ ≤ 1 / 2 := by
  refine norm_le_of_inner_unit _ (by norm_num) fun u hu => ?_
  have hint := hq.integrable_ouG θ x
  have hcomm := (((innerSL ℝ).flip u).integral_comp_comm hint).symm
  change inner ℝ (ouG q θ x) u = _ at hcomm
  rw [hcomm]
  have hint_in : Integrable (fun w => inner ℝ ((q (Real.cos θ • x + Real.sin θ • w) - 1) • w) u) (stdGauss d) :=
    ((innerSL ℝ).flip u).integrable_comp hint
  calc |∫ w, ((innerSL ℝ).flip u) ((q (Real.cos θ • x + Real.sin θ • w) - 1) • w) ∂stdGauss d|
      ≤ ∫ w, |((innerSL ℝ).flip u) ((q (Real.cos θ • x + Real.sin θ • w) - 1) • w)| ∂stdGauss d :=
        abs_integral_le_integral_abs
    _ ≤ ∫ w, (1 / 2 : ℝ) * |inner ℝ u w| ∂stdGauss d := by
        refine integral_mono hint_in.abs ((integrable_abs_inner_stdGauss u).const_mul (1 / 2)) fun w => ?_
        simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left,
          real_inner_comm w u, abs_mul]
        have hqw := hq.2.1 (Real.cos θ • x + Real.sin θ • w)
        have h1 : |q (Real.cos θ • x + Real.sin θ • w) - 1| ≤ 1 / 2 :=
          abs_le.mpr ⟨by linarith [hqw.1], by linarith [hqw.2]⟩
        exact mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
    _ = (1 / 2 : ℝ) * ∫ w, |inner ℝ u w| ∂stdGauss d := integral_const_mul _ _
    _ ≤ (1 / 2 : ℝ) * 1 := mul_le_mul_of_nonneg_left (le_trans (stdGauss_integral_abs_inner_le u) hu) (by norm_num)
    _ = 1 / 2 := by ring

/-- Dimension-free speed bound: `‖ouW q θ x‖ ≤ 1` everywhere! -/
lemma ouW_norm_le {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouW q θ x‖ ≤ 1 := by
  unfold ouW
  rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv]
  have hq_ge : (1 / 2 : ℝ) ≤ ouQ q θ x := (ouQ_bounds hq θ x).1
  rw [abs_of_pos (by linarith : 0 < ouQ q θ x)]
  have hinv : (ouQ q θ x)⁻¹ ≤ 2 := by
    rw [inv_le_comm₀ (by linarith) (by norm_num)]; linarith
  calc (ouQ q θ x)⁻¹ * ‖ouG q θ x‖ ≤ 2 * (1 / 2) :=
        mul_le_mul hinv (ouG_norm_le hq θ x) (norm_nonneg _) (by norm_num)
    _ = 1 := by ring

lemma ouQ_lip_x {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)) :
    |ouQ q θ x₁ - ouQ q θ x₂| ≤ K * ‖x₁ - x₂‖ := by
  unfold ouQ
  rw [← integral_sub (hq.integrable_comp θ x₁) (hq.integrable_comp θ x₂)]
  calc |∫ w, (q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) ∂stdGauss d|
      ≤ ∫ w, |q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)| ∂stdGauss d :=
        abs_integral_le_integral_abs
    _ ≤ ∫ _w, K * ‖x₁ - x₂‖ ∂stdGauss d := by
        refine integral_mono ((hq.integrable_comp θ x₁).sub (hq.integrable_comp θ x₂)).abs (integrable_const _) fun w => ?_
        have hdiff : (Real.cos θ • x₁ + Real.sin θ • w) - (Real.cos θ • x₂ + Real.sin θ • w) =
            Real.cos θ • (x₁ - x₂) := by module
        calc |q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)|
            ≤ K * ‖(Real.cos θ • x₁ + Real.sin θ • w) - (Real.cos θ • x₂ + Real.sin θ • w)‖ := hq.2.2.2 _ _
          _ = K * (|Real.cos θ| * ‖x₁ - x₂‖) := by rw [hdiff, norm_smul, Real.norm_eq_abs]
          _ ≤ K * (1 * ‖x₁ - x₂‖) := mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one θ) (norm_nonneg _)) hq.1
          _ = K * ‖x₁ - x₂‖ := by ring
    _ = K * ‖x₁ - x₂‖ := by simp

lemma ouG_lip_x {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)) :
    ‖ouG q θ x₁ - ouG q θ x₂‖ ≤ K * ‖x₁ - x₂‖ := by
  refine norm_le_of_inner_unit _ (mul_nonneg hq.1 (norm_nonneg _)) fun u hu => ?_
  have h1 := hq.integrable_ouG θ x₁
  have h2 := hq.integrable_ouG θ x₂
  have hsub : ouG q θ x₁ - ouG q θ x₂ =
      ∫ w, (q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) • w ∂stdGauss d := by
    unfold ouG; rw [← integral_sub h1 h2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [← sub_smul]; congr 1; ring
  have hint_sub : Integrable (fun w => (q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) • w) (stdGauss d) :=
    (h1.sub h2).congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.sub_apply]; rw [← sub_smul]; congr 1; ring)
  rw [hsub]
  have hcomm := (((innerSL ℝ).flip u).integral_comp_comm hint_sub).symm
  change inner ℝ _ u = _ at hcomm
  rw [hcomm]
  calc |∫ w, ((innerSL ℝ).flip u) ((q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) • w) ∂stdGauss d|
      ≤ ∫ w, |((innerSL ℝ).flip u) ((q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) • w)| ∂stdGauss d :=
        abs_integral_le_integral_abs
    _ ≤ ∫ w, (K * ‖x₁ - x₂‖) * |inner ℝ u w| ∂stdGauss d := by
        refine integral_mono (((innerSL ℝ).flip u).integrable_comp hint_sub).abs
          ((integrable_abs_inner_stdGauss u).const_mul _) fun w => ?_
        simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left,
          real_inner_comm w u, abs_mul]
        have hdiff : (Real.cos θ • x₁ + Real.sin θ • w) - (Real.cos θ • x₂ + Real.sin θ • w) =
            Real.cos θ • (x₁ - x₂) := by module
        have hq_lip : |q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)| ≤ K * ‖x₁ - x₂‖ := by
          calc _ ≤ K * ‖Real.cos θ • (x₁ - x₂)‖ := by rw [← hdiff]; exact hq.2.2.2 _ _
            _ = K * (|Real.cos θ| * ‖x₁ - x₂‖) := by rw [norm_smul, Real.norm_eq_abs]
            _ ≤ K * (1 * ‖x₁ - x₂‖) := mul_le_mul_of_nonneg_left
                  (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one θ) (norm_nonneg _)) hq.1
            _ = K * ‖x₁ - x₂‖ := by ring
        exact mul_le_mul_of_nonneg_right hq_lip (abs_nonneg _)
    _ = (K * ‖x₁ - x₂‖) * ∫ w, |inner ℝ u w| ∂stdGauss d := integral_const_mul _ _
    _ ≤ (K * ‖x₁ - x₂‖) * 1 := mul_le_mul_of_nonneg_left (le_trans (stdGauss_integral_abs_inner_le u) hu)
          (mul_nonneg hq.1 (norm_nonneg _))
    _ = K * ‖x₁ - x₂‖ := by ring

/-- Uniform `(4 K)`-Lipschitz bound of `ouW` in `x`, independent of `θ` and `d`! -/
lemma ouW_lip_x {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ : ℝ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)) :
    ‖ouW q θ x₁ - ouW q θ x₂‖ ≤ 4 * K * ‖x₁ - x₂‖ := by
  unfold ouW
  have hQ1 : (1 / 2 : ℝ) ≤ ouQ q θ x₁ := (ouQ_bounds hq θ x₁).1
  have hQ2 : (1 / 2 : ℝ) ≤ ouQ q θ x₂ := (ouQ_bounds hq θ x₂).1
  have hQ1_pos : 0 < ouQ q θ x₁ := by linarith
  have hQ2_pos : 0 < ouQ q θ x₂ := by linarith
  have hsplit : -(ouQ q θ x₁)⁻¹ • ouG q θ x₁ - -(ouQ q θ x₂)⁻¹ • ouG q θ x₂ =
      -(ouQ q θ x₁)⁻¹ • (ouG q θ x₁ - ouG q θ x₂) +
        ((ouQ q θ x₁ - ouQ q θ x₂) / (ouQ q θ x₁ * ouQ q θ x₂)) • ouG q θ x₂ := by
    have hinv : -(ouQ q θ x₁)⁻¹ + (ouQ q θ x₂)⁻¹ = (ouQ q θ x₁ - ouQ q θ x₂) / (ouQ q θ x₁ * ouQ q θ x₂) := by
      field_simp [hQ1_pos.ne', hQ2_pos.ne']; ring
    rw [← hinv, smul_sub, add_smul]; module
  rw [hsplit]
  have h1 : ‖-(ouQ q θ x₁)⁻¹ • (ouG q θ x₁ - ouG q θ x₂)‖ ≤ 2 * K * ‖x₁ - x₂‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv, abs_of_pos hQ1_pos]
    have hinv : (ouQ q θ x₁)⁻¹ ≤ 2 := by rw [inv_le_comm₀ hQ1_pos (by norm_num)]; linarith
    calc (ouQ q θ x₁)⁻¹ * ‖ouG q θ x₁ - ouG q θ x₂‖ ≤ 2 * (K * ‖x₁ - x₂‖) :=
          mul_le_mul hinv (ouG_lip_x hq θ x₁ x₂) (norm_nonneg _) (by norm_num)
      _ = 2 * K * ‖x₁ - x₂‖ := by ring
  have h2 : ‖((ouQ q θ x₁ - ouQ q θ x₂) / (ouQ q θ x₁ * ouQ q θ x₂)) • ouG q θ x₂‖ ≤ 2 * K * ‖x₁ - x₂‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos (mul_pos hQ1_pos hQ2_pos)]
    have hden : (1 / 4 : ℝ) ≤ ouQ q θ x₁ * ouQ q θ x₂ := by nlinarith
    have hfrac : |ouQ q θ x₁ - ouQ q θ x₂| / (ouQ q θ x₁ * ouQ q θ x₂) ≤ 4 * K * ‖x₁ - x₂‖ := by
      calc |ouQ q θ x₁ - ouQ q θ x₂| / (ouQ q θ x₁ * ouQ q θ x₂)
          ≤ (K * ‖x₁ - x₂‖) / (1 / 4) := div_le_div₀ (mul_nonneg hq.1 (norm_nonneg _)) (ouQ_lip_x hq θ x₁ x₂) (by norm_num) hden
        _ = 4 * K * ‖x₁ - x₂‖ := by ring
    calc _ ≤ (4 * K * ‖x₁ - x₂‖) * (1 / 2) :=
          mul_le_mul hfrac (ouG_norm_le hq θ x₂) (norm_nonneg _) (by nlinarith [hq.1, norm_nonneg (x₁ - x₂)])
      _ = 2 * K * ‖x₁ - x₂‖ := by ring
  linarith only [norm_add_le (-(ouQ q θ x₁)⁻¹ • (ouG q θ x₁ - ouG q θ x₂))
    (((ouQ q θ x₁ - ouQ q θ x₂) / (ouQ q θ x₁ * ouQ q θ x₂)) • ouG q θ x₂), h1, h2]

private lemma norm_rot_diff_le (θ₁ θ₂ : ℝ) (x w : EuclideanSpace ℝ (Fin d)) :
    ‖(Real.cos θ₁ • x + Real.sin θ₁ • w) - (Real.cos θ₂ • x + Real.sin θ₂ • w)‖ ≤
      (‖x‖ + ‖w‖) * |θ₁ - θ₂| := by
  have heq : (Real.cos θ₁ • x + Real.sin θ₁ • w) - (Real.cos θ₂ • x + Real.sin θ₂ • w) =
      (Real.cos θ₁ - Real.cos θ₂) • x + (Real.sin θ₁ - Real.sin θ₂) • w := by module
  rw [heq]
  have hc : |Real.cos θ₁ - Real.cos θ₂| ≤ |θ₁ - θ₂| := by
    simpa [Real.dist_eq] using Real.lipschitzWith_cos.dist_le_mul θ₁ θ₂
  have hs : |Real.sin θ₁ - Real.sin θ₂| ≤ |θ₁ - θ₂| := by
    simpa [Real.dist_eq] using Real.lipschitzWith_sin.dist_le_mul θ₁ θ₂
  calc ‖(Real.cos θ₁ - Real.cos θ₂) • x + (Real.sin θ₁ - Real.sin θ₂) • w‖
      ≤ ‖(Real.cos θ₁ - Real.cos θ₂) • x‖ + ‖(Real.sin θ₁ - Real.sin θ₂) • w‖ := norm_add_le _ _
    _ = |Real.cos θ₁ - Real.cos θ₂| * ‖x‖ + |Real.sin θ₁ - Real.sin θ₂| * ‖w‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ |θ₁ - θ₂| * ‖x‖ + |θ₁ - θ₂| * ‖w‖ :=
        add_le_add (mul_le_mul_of_nonneg_right hc (norm_nonneg x)) (mul_le_mul_of_nonneg_right hs (norm_nonneg w))
    _ = (‖x‖ + ‖w‖) * |θ₁ - θ₂| := by ring

lemma ouQ_lip_theta {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ₁ θ₂ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    |ouQ q θ₁ x - ouQ q θ₂ x| ≤ K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
  unfold ouQ
  rw [← integral_sub (hq.integrable_comp θ₁ x) (hq.integrable_comp θ₂ x)]
  have hint_norm : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  calc |∫ w, (q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)) ∂stdGauss d|
      ≤ ∫ w, |q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)| ∂stdGauss d :=
        abs_integral_le_integral_abs
    _ ≤ ∫ w, K * |θ₁ - θ₂| * (‖x‖ + ‖w‖) ∂stdGauss d := by
        refine integral_mono ((hq.integrable_comp θ₁ x).sub (hq.integrable_comp θ₂ x)).abs
          (((integrable_const ‖x‖).add hint_norm).const_mul _) fun w => ?_
        calc _ ≤ K * ‖(Real.cos θ₁ • x + Real.sin θ₁ • w) - (Real.cos θ₂ • x + Real.sin θ₂ • w)‖ := hq.2.2.2 _ _
          _ ≤ K * ((‖x‖ + ‖w‖) * |θ₁ - θ₂|) := mul_le_mul_of_nonneg_left (norm_rot_diff_le θ₁ θ₂ x w) hq.1
          _ = K * |θ₁ - θ₂| * (‖x‖ + ‖w‖) := by ring
    _ = K * |θ₁ - θ₂| * (‖x‖ + ∫ w, ‖w‖ ∂stdGauss d) := by
        rw [integral_const_mul, integral_add (integrable_const _) hint_norm]; simp
    _ ≤ K * |θ₁ - θ₂| * (‖x‖ + Real.sqrt d) :=
        mul_le_mul_of_nonneg_left (by linarith [stdGauss_integral_norm_le d]) (mul_nonneg hq.1 (abs_nonneg _))
    _ = K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by ring

lemma ouG_lip_theta {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ₁ θ₂ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouG q θ₁ x - ouG q θ₂ x‖ ≤ K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
  have hK := hq.1
  refine norm_le_of_inner_unit _ (by positivity) fun u hu => ?_
  have h1 := hq.integrable_ouG θ₁ x
  have h2 := hq.integrable_ouG θ₂ x
  have hsub : ouG q θ₁ x - ouG q θ₂ x =
      ∫ w, (q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)) • w ∂stdGauss d := by
    unfold ouG; rw [← integral_sub h1 h2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [← sub_smul]; congr 1; ring
  have hint_sub : Integrable (fun w => (q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)) • w) (stdGauss d) :=
    (h1.sub h2).congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.sub_apply]; rw [← sub_smul]; congr 1; ring)
  rw [hsub]
  have hcomm := (((innerSL ℝ).flip u).integral_comp_comm hint_sub).symm
  change inner ℝ _ u = _ at hcomm
  rw [hcomm]
  have hint_rhs : Integrable (fun w => K * |θ₁ - θ₂| * (‖x‖ * |inner ℝ u w| + ‖w‖ * |inner ℝ u w|)) (stdGauss d) :=
    (((integrable_abs_inner_stdGauss u).const_mul ‖x‖).add (integrable_norm_mul_abs_inner_stdGauss u)).const_mul _
  calc |∫ w, ((innerSL ℝ).flip u) ((q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)) • w) ∂stdGauss d|
      ≤ ∫ w, |((innerSL ℝ).flip u) ((q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)) • w)| ∂stdGauss d :=
        abs_integral_le_integral_abs
    _ ≤ ∫ w, K * |θ₁ - θ₂| * (‖x‖ * |inner ℝ u w| + ‖w‖ * |inner ℝ u w|) ∂stdGauss d := by
        refine integral_mono (((innerSL ℝ).flip u).integrable_comp hint_sub).abs hint_rhs fun w => ?_
        simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left, abs_mul]
        rw [real_inner_comm u w]
        have hq_d : |q (Real.cos θ₁ • x + Real.sin θ₁ • w) - q (Real.cos θ₂ • x + Real.sin θ₂ • w)| ≤
            K * (‖x‖ + ‖w‖) * |θ₁ - θ₂| := by
          calc _ ≤ K * ‖(Real.cos θ₁ • x + Real.sin θ₁ • w) - (Real.cos θ₂ • x + Real.sin θ₂ • w)‖ := hq.2.2.2 _ _
            _ ≤ K * ((‖x‖ + ‖w‖) * |θ₁ - θ₂|) := mul_le_mul_of_nonneg_left (norm_rot_diff_le θ₁ θ₂ x w) hq.1
            _ = K * (‖x‖ + ‖w‖) * |θ₁ - θ₂| := by ring
        calc _ ≤ (K * (‖x‖ + ‖w‖) * |θ₁ - θ₂|) * |inner ℝ u w| := mul_le_mul_of_nonneg_right hq_d (abs_nonneg _)
          _ = K * |θ₁ - θ₂| * (‖x‖ * |inner ℝ u w| + ‖w‖ * |inner ℝ u w|) := by ring
    _ = K * |θ₁ - θ₂| * (‖x‖ * (∫ w, |inner ℝ u w| ∂stdGauss d) + ∫ w, ‖w‖ * |inner ℝ u w| ∂stdGauss d) := by
        rw [integral_const_mul, integral_add ((integrable_abs_inner_stdGauss u).const_mul ‖x‖)
          (integrable_norm_mul_abs_inner_stdGauss u), integral_const_mul]
    _ ≤ K * |θ₁ - θ₂| * (‖x‖ * 1 + Real.sqrt d) := by
        refine mul_le_mul_of_nonneg_left (add_le_add ?_ (integral_norm_mul_abs_inner_le hu)) (mul_nonneg hq.1 (abs_nonneg _))
        exact mul_le_mul_of_nonneg_left (le_trans (stdGauss_integral_abs_inner_le u) hu) (norm_nonneg x)
    _ = K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by ring

lemma ouW_lip_theta {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (θ₁ θ₂ : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouW q θ₁ x - ouW q θ₂ x‖ ≤ 4 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
  unfold ouW
  have hQ1 : (1 / 2 : ℝ) ≤ ouQ q θ₁ x := (ouQ_bounds hq θ₁ x).1
  have hQ2 : (1 / 2 : ℝ) ≤ ouQ q θ₂ x := (ouQ_bounds hq θ₂ x).1
  have hQ1_pos : 0 < ouQ q θ₁ x := by linarith
  have hQ2_pos : 0 < ouQ q θ₂ x := by linarith
  have hsplit : -(ouQ q θ₁ x)⁻¹ • ouG q θ₁ x - -(ouQ q θ₂ x)⁻¹ • ouG q θ₂ x =
      -(ouQ q θ₁ x)⁻¹ • (ouG q θ₁ x - ouG q θ₂ x) +
        ((ouQ q θ₁ x - ouQ q θ₂ x) / (ouQ q θ₁ x * ouQ q θ₂ x)) • ouG q θ₂ x := by
    have hinv : -(ouQ q θ₁ x)⁻¹ + (ouQ q θ₂ x)⁻¹ = (ouQ q θ₁ x - ouQ q θ₂ x) / (ouQ q θ₁ x * ouQ q θ₂ x) := by
      field_simp [hQ1_pos.ne', hQ2_pos.ne']; ring
    rw [← hinv, smul_sub, add_smul]; module
  rw [hsplit]
  have h1 : ‖-(ouQ q θ₁ x)⁻¹ • (ouG q θ₁ x - ouG q θ₂ x)‖ ≤ 2 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
    rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv, abs_of_pos hQ1_pos]
    have hinv : (ouQ q θ₁ x)⁻¹ ≤ 2 := by rw [inv_le_comm₀ hQ1_pos (by norm_num)]; linarith
    calc _ ≤ 2 * (K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂|) :=
          mul_le_mul hinv (ouG_lip_theta hq θ₁ θ₂ x) (norm_nonneg _) (by norm_num)
      _ = 2 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by ring
  have h2 : ‖((ouQ q θ₁ x - ouQ q θ₂ x) / (ouQ q θ₁ x * ouQ q θ₂ x)) • ouG q θ₂ x‖ ≤
      2 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
    rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos (mul_pos hQ1_pos hQ2_pos)]
    have hden : (1 / 4 : ℝ) ≤ ouQ q θ₁ x * ouQ q θ₂ x := by nlinarith
    have hK := hq.1
    have hnn : 0 ≤ K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by positivity
    have hfrac : |ouQ q θ₁ x - ouQ q θ₂ x| / (ouQ q θ₁ x * ouQ q θ₂ x) ≤
        4 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by
      calc _ ≤ (K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂|) / (1 / 4) :=
            div_le_div₀ hnn (ouQ_lip_theta hq θ₁ θ₂ x) (by norm_num) hden
        _ = 4 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by ring
    calc _ ≤ (4 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂|) * (1 / 2) :=
          mul_le_mul hfrac (ouG_norm_le hq θ₂ x) (norm_nonneg _) (by linarith)
      _ = 2 * K * (‖x‖ + Real.sqrt d) * |θ₁ - θ₂| := by ring
  linarith only [norm_add_le (-(ouQ q θ₁ x)⁻¹ • (ouG q θ₁ x - ouG q θ₂ x))
    (((ouQ q θ₁ x - ouQ q θ₂ x) / (ouQ q θ₁ x * ouQ q θ₂ x)) • ouG q θ₂ x), h1, h2]

end OUFields

/-! ### Part 3: Weak Continuity Equation via Block Rotation -/

section ContinuityEquation

/-- Exact weak continuity equation for ANY bounded `C¹` test `F` (no smoothness on `q` needed!):
`d/dθ ∫ F(x) ouQ(θ, x) dγ = ∫ -(DF x (ouG q θ x)) dγ`. -/
lemma hasDerivAt_ouQ_pairing {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {F : EuclideanSpace ℝ (Fin d) → ℝ} {DF : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)}
    (hfd : ∀ x, HasFDerivAt F (DF x) x) (hDF_cont : Continuous DF)
    {M₀ M₁ : ℝ} (hM₀ : 0 ≤ M₀) (hM₁ : 0 ≤ M₁)
    (hF_bd : ∀ x, |F x| ≤ M₀) (hDF_bd : ∀ x, ‖DF x‖ ≤ M₁) (θ₀ : ℝ) :
    HasDerivAt (fun θ => ∫ x, F x * ouQ q θ x ∂stdGauss d)
      (∫ x, -(DF x (ouG q θ₀ x)) ∂stdGauss d) θ₀ := by
  have hF_cont : Continuous F := continuous_iff_continuousAt.mpr fun x => (hfd x).continuousAt
  -- Step 1: Rewrite `∫ F(x) ouQ(θ, x) dγ = ∫ p, F(cos θ • p.1 - sin θ • p.2) * q(p.1) d(γ × γ)`!
  have hrew : ∀ θ : ℝ, ∫ x, F x * ouQ q θ x ∂stdGauss d =
      ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        F (Real.cos θ • p.1 - Real.sin θ • p.2) * q p.1 ∂((stdGauss d).prod (stdGauss d)) := fun θ => by
    have hint1 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        F p.1 * q (Real.cos θ • p.1 + Real.sin θ • p.2)) ((stdGauss d).prod (stdGauss d)) := by
      refine Integrable.mono' (integrable_const (M₀ * (3 / 2)))
        ((hF_cont.comp continuous_fst).mul (hq.continuous.comp
          (((continuous_const_smul (Real.cos θ)).comp continuous_fst).add
            ((continuous_const_smul (Real.sin θ)).comp continuous_snd)))).aestronglyMeasurable ?_
      filter_upwards with p
      have hqp := hq.2.1 (Real.cos θ • p.1 + Real.sin θ • p.2)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ q (Real.cos θ • p.1 + Real.sin θ • p.2) by linarith [hqp.1])]
      exact mul_le_mul (hF_bd p.1) hqp.2 (by linarith [hqp.1]) hM₀
    have hfub : ∫ x, F x * ouQ q θ x ∂stdGauss d =
        ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
          F p.1 * q (Real.cos θ • p.1 + Real.sin θ • p.2) ∂((stdGauss d).prod (stdGauss d)) := by
      rw [MeasureTheory.integral_prod _ hint1]
      refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
      dsimp only; unfold ouQ; rw [← integral_const_mul]
    rw [hfub]
    have hmap := MeasureTheory.integral_map (μ := (stdGauss d).prod (stdGauss d))
      (continuous_rot2 θ).measurable.aemeasurable
      (by rw [stdGauss_prod_rot_invariant θ]; exact hint1.aestronglyMeasurable)
    rw [stdGauss_prod_rot_invariant θ] at hmap
    rw [hmap]
    refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
    dsimp [rot2]
    have hcs : Real.cos θ • (Real.cos θ • p.1 - Real.sin θ • p.2) +
        Real.sin θ • (Real.sin θ • p.1 + Real.cos θ • p.2) = p.1 := by
      have h1 : (Real.cos θ ^ 2 + Real.sin θ ^ 2) • p.1 = p.1 := by rw [Real.cos_sq_add_sin_sq, one_smul]
      rw [smul_sub, smul_add, smul_smul, smul_smul, smul_smul, smul_smul]
      have h2 : (Real.cos θ * Real.cos θ) • p.1 - (Real.cos θ * Real.sin θ) • p.2 +
          ((Real.sin θ * Real.sin θ) • p.1 + (Real.sin θ * Real.cos θ) • p.2) =
          (Real.cos θ ^ 2 + Real.sin θ ^ 2) • p.1 := by module
      rw [h2, h1]
    rw [hcs]
  rw [show (fun θ => ∫ x, F x * ouQ q θ x ∂stdGauss d) =
      fun θ => ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        F (Real.cos θ • p.1 - Real.sin θ • p.2) * q p.1 ∂((stdGauss d).prod (stdGauss d)) from funext hrew]
  -- Step 2: Differentiate under the product integral!
  let G : ℝ → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) → ℝ :=
    fun θ p => F (Real.cos θ • p.1 - Real.sin θ • p.2) * q p.1
  let G' : ℝ → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) → ℝ :=
    fun θ p => -(DF (Real.cos θ • p.1 - Real.sin θ • p.2) (Real.sin θ • p.1 + Real.cos θ • p.2)) * q p.1
  have hdiff_pt : ∀ p (θ : ℝ), HasDerivAt (fun t => G t p) (G' θ p) θ := fun p θ => by
    have harg : HasDerivAt (fun t : ℝ => Real.cos t • p.1 - Real.sin t • p.2)
        (-(Real.sin θ • p.1 + Real.cos θ • p.2)) θ := by
      have h1 := ((Real.hasDerivAt_cos θ).smul_const p.1).sub ((Real.hasDerivAt_sin θ).smul_const p.2)
      exact h1.congr_deriv (by module)
    have hcomp := ((hfd (Real.cos θ • p.1 - Real.sin θ • p.2)).comp_hasDerivAt θ harg).mul_const (q p.1)
    exact hcomp.congr_deriv (by dsimp [G']; rw [map_neg])
  have hG_meas : ∀ θ, AEStronglyMeasurable (G θ) ((stdGauss d).prod (stdGauss d)) := fun θ =>
    ((hF_cont.comp (((continuous_const_smul (Real.cos θ)).comp continuous_fst).sub
      ((continuous_const_smul (Real.sin θ)).comp continuous_snd))).mul
      (hq.continuous.comp continuous_fst)).aestronglyMeasurable
  have hG_int : Integrable (G θ₀) ((stdGauss d).prod (stdGauss d)) := by
    refine Integrable.mono' (integrable_const (M₀ * (3 / 2))) (hG_meas θ₀) ?_
    filter_upwards with p
    have hqp := hq.2.1 p.1
    rw [Real.norm_eq_abs]; dsimp [G]
    rw [abs_mul, abs_of_nonneg (show 0 ≤ q p.1 by linarith [hqp.1])]
    exact mul_le_mul (hF_bd _) hqp.2 (by linarith [hqp.1]) hM₀
  have hG'_meas : AEStronglyMeasurable (G' θ₀) ((stdGauss d).prod (stdGauss d)) := by
    have hev : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        DF (Real.cos θ₀ • p.1 - Real.sin θ₀ • p.2) (Real.sin θ₀ • p.1 + Real.cos θ₀ • p.2)) :=
      isBoundedBilinearMap_apply.continuous.comp
        ((hDF_cont.comp (((continuous_const_smul (Real.cos θ₀)).comp continuous_fst).sub
          ((continuous_const_smul (Real.sin θ₀)).comp continuous_snd))).prodMk
          (((continuous_const_smul (Real.sin θ₀)).comp continuous_fst).add
            ((continuous_const_smul (Real.cos θ₀)).comp continuous_snd)))
    exact (hev.neg.mul (hq.continuous.comp continuous_fst)).aestronglyMeasurable
  have hdom_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (3 / 2 : ℝ) * M₁ * (‖p.1‖ + ‖p.2‖)) ((stdGauss d).prod (stdGauss d)) := by
    have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    have hp1 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => ‖p.1‖)
        ((stdGauss d).prod (stdGauss d)) := h1.comp_fst (stdGauss d)
    have hp2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => ‖p.2‖)
        ((stdGauss d).prod (stdGauss d)) := h1.comp_snd (stdGauss d)
    exact (hp1.add hp2).const_mul _
  have hbd : ∀ p (θ : ℝ), ‖G' θ p‖ ≤ (3 / 2 : ℝ) * M₁ * (‖p.1‖ + ‖p.2‖) := fun p θ => by
    have hqp := hq.2.1 p.1
    rw [Real.norm_eq_abs]; dsimp [G']
    rw [abs_mul, abs_neg, abs_of_nonneg (show 0 ≤ q p.1 by linarith [hqp.1])]
    have hvec : ‖Real.sin θ • p.1 + Real.cos θ • p.2‖ ≤ ‖p.1‖ + ‖p.2‖ := by
      calc ‖Real.sin θ • p.1 + Real.cos θ • p.2‖
          ≤ ‖Real.sin θ • p.1‖ + ‖Real.cos θ • p.2‖ := norm_add_le _ _
        _ = |Real.sin θ| * ‖p.1‖ + |Real.cos θ| * ‖p.2‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
        _ ≤ 1 * ‖p.1‖ + 1 * ‖p.2‖ :=
            add_le_add (mul_le_mul_of_nonneg_right (Real.abs_sin_le_one θ) (norm_nonneg _))
              (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one θ) (norm_nonneg _))
        _ = ‖p.1‖ + ‖p.2‖ := by ring
    have hDF_app : |DF (Real.cos θ • p.1 - Real.sin θ • p.2) (Real.sin θ • p.1 + Real.cos θ • p.2)| ≤
        M₁ * (‖p.1‖ + ‖p.2‖) := by
      calc |DF _ _| = ‖DF (Real.cos θ • p.1 - Real.sin θ • p.2) (Real.sin θ • p.1 + Real.cos θ • p.2)‖ := rfl
        _ ≤ ‖DF (Real.cos θ • p.1 - Real.sin θ • p.2)‖ * ‖Real.sin θ • p.1 + Real.cos θ • p.2‖ :=
            ContinuousLinearMap.le_opNorm _ _
        _ ≤ M₁ * (‖p.1‖ + ‖p.2‖) := mul_le_mul (hDF_bd _) hvec (norm_nonneg _) hM₁
    calc _ ≤ (M₁ * (‖p.1‖ + ‖p.2‖)) * (3 / 2) :=
          mul_le_mul hDF_app hqp.2 (by linarith [hqp.1]) (by positivity)
      _ = (3 / 2 : ℝ) * M₁ * (‖p.1‖ + ‖p.2‖) := by ring
  have hres := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := (stdGauss d).prod (stdGauss d))
    (s := Metric.closedBall θ₀ 1) (Metric.closedBall_mem_nhds θ₀ zero_lt_one)
    (Filter.Eventually.of_forall hG_meas) hG_int hG'_meas
    (Filter.Eventually.of_forall fun p θ _ => hbd p θ) hdom_int
    (Filter.Eventually.of_forall fun p θ _ => hdiff_pt p θ)
  -- Step 3: Rotate back to identify the derivative as `∫ x, -(DF x (ouG q θ₀ x)) ∂stdGauss d`!
  refine hres.2.congr_deriv ?_
  have hint_back : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      -(DF p.1 p.2) * q (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2)) ((stdGauss d).prod (stdGauss d)) := by
    have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        -(DF p.1 p.2) * q (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2)) :=
      ((isBoundedBilinearMap_apply.continuous.comp ((hDF_cont.comp continuous_fst).prodMk continuous_snd)).neg).mul
        (hq.continuous.comp (((continuous_const_smul (Real.cos θ₀)).comp continuous_fst).add
          ((continuous_const_smul (Real.sin θ₀)).comp continuous_snd)))
    have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' ((h1.comp_snd (stdGauss d)).const_mul ((3 / 2) * M₁)) hcont.aestronglyMeasurable ?_
    filter_upwards with p
    have hqp := hq.2.1 (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2)
    rw [Real.norm_eq_abs, abs_mul, abs_neg, abs_of_nonneg (show 0 ≤ q (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2) by linarith [hqp.1])]
    have hDF_p : |DF p.1 p.2| ≤ M₁ * ‖p.2‖ :=
      le_trans (ContinuousLinearMap.le_opNorm (DF p.1) p.2) (mul_le_mul_of_nonneg_right (hDF_bd p.1) (norm_nonneg p.2))
    calc |DF p.1 p.2| * q (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2)
        ≤ (M₁ * ‖p.2‖) * (3 / 2) := mul_le_mul hDF_p hqp.2 (by linarith [hqp.1]) (by positivity)
      _ = (3 / 2) * M₁ * ‖p.2‖ := by ring
  have hmap := MeasureTheory.integral_map (μ := (stdGauss d).prod (stdGauss d))
    (continuous_rot2 θ₀).measurable.aemeasurable
    (by rw [stdGauss_prod_rot_invariant θ₀]; exact hint_back.aestronglyMeasurable)
  rw [stdGauss_prod_rot_invariant θ₀] at hmap
  have hrot_eq : ∫ p, G' θ₀ p ∂((stdGauss d).prod (stdGauss d)) =
      ∫ p, -(DF p.1 p.2) * q (Real.cos θ₀ • p.1 + Real.sin θ₀ • p.2) ∂((stdGauss d).prod (stdGauss d)) := by
    rw [hmap]
    refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
    dsimp [G', rot2]
    have hcs : Real.cos θ₀ • (Real.cos θ₀ • p.1 - Real.sin θ₀ • p.2) +
        Real.sin θ₀ • (Real.sin θ₀ • p.1 + Real.cos θ₀ • p.2) = p.1 := by
      have h1 : (Real.cos θ₀ ^ 2 + Real.sin θ₀ ^ 2) • p.1 = p.1 := by rw [Real.cos_sq_add_sin_sq, one_smul]
      rw [smul_sub, smul_add, smul_smul, smul_smul, smul_smul, smul_smul]
      have h2 : (Real.cos θ₀ * Real.cos θ₀) • p.1 - (Real.cos θ₀ * Real.sin θ₀) • p.2 +
          ((Real.sin θ₀ * Real.sin θ₀) • p.1 + (Real.sin θ₀ * Real.cos θ₀) • p.2) =
          (Real.cos θ₀ ^ 2 + Real.sin θ₀ ^ 2) • p.1 := by module
      rw [h2, h1]
    rw [hcs]
  rw [hrot_eq, MeasureTheory.integral_prod _ hint_back]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  -- Subtract `0 = ∫ -(DF x w) dγ(w)` to match `-(DF x (ouG q θ₀ x))`!
  have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) => DF x w) (stdGauss d) := by
    have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' (h1.const_mul ‖DF x‖) (DF x).continuous.aestronglyMeasurable ?_
    filter_upwards with w
    exact ContinuousLinearMap.le_opNorm (DF x) w
  have hzero_w : ∫ w, DF x w ∂stdGauss d = 0 := by
    let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
    have hsym := MeasureTheory.integral_map (μ := stdGauss d)
      eNeg.continuous.measurable.aemeasurable
      (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact hint_w.aestronglyMeasurable) (f := fun w => DF x w)
    rw [stdGauss_map_linearIsometryEquiv eNeg] at hsym
    have hneg : ∫ w, DF x (eNeg w) ∂stdGauss d = -(∫ w, DF x w ∂stdGauss d) := by
      have : (fun w => DF x (eNeg w)) = fun w => -(DF x w) := funext fun w => map_neg (DF x) w
      rw [this, integral_neg]
    linarith only [hsym, hneg]
  have hcomm := ((DF x).integral_comp_comm (hq.integrable_ouG θ₀ x)).symm
  change DF x (ouG q θ₀ x) = ∫ w, DF x ((q (Real.cos θ₀ • x + Real.sin θ₀ • w) - 1) • w) ∂stdGauss d at hcomm
  dsimp only
  rw [hcomm, ← integral_neg]
  have hint_prod_x : Integrable (fun w => -(DF x w) * q (Real.cos θ₀ • x + Real.sin θ₀ • w)) (stdGauss d) := by
    have hnorm1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' (hnorm1.const_mul ((3 / 2) * M₁))
      ((DF x).continuous.neg.mul (hq.continuous.comp (continuous_const.add (continuous_const_smul (Real.sin θ₀))))).aestronglyMeasurable ?_
    filter_upwards with w
    have hqw := hq.2.1 (Real.cos θ₀ • x + Real.sin θ₀ • w)
    rw [Real.norm_eq_abs, abs_mul, abs_neg, abs_of_nonneg (show 0 ≤ q (Real.cos θ₀ • x + Real.sin θ₀ • w) by linarith [hqw.1])]
    have hDF_w : |DF x w| ≤ M₁ * ‖w‖ :=
      le_trans (ContinuousLinearMap.le_opNorm (DF x) w) (mul_le_mul_of_nonneg_right (hDF_bd x) (norm_nonneg w))
    calc |DF x w| * q (Real.cos θ₀ • x + Real.sin θ₀ • w) ≤ (M₁ * ‖w‖) * (3 / 2) :=
          mul_le_mul hDF_w hqw.2 (by linarith [hqw.1]) (by positivity)
      _ = (3 / 2) * M₁ * ‖w‖ := by ring
  have hrew_sub : (fun w => -(DF x ((q (Real.cos θ₀ • x + Real.sin θ₀ • w) - 1) • w))) =
      fun w => -(DF x w) * q (Real.cos θ₀ • x + Real.sin θ₀ • w) + DF x w := funext fun w => by
    rw [map_smul, smul_eq_mul]; ring
  rw [hrew_sub, integral_add hint_prod_x hint_w, hzero_w, add_zero]

end ContinuityEquation

/-! ### Part 4: Tail-Recursive Forward Euler Flow, Convergence, and `ouTransportMap` -/

section EulerFlow

/-- Tail-recursive forward Euler loop from angle `a` with step `h` for `k` steps:
`eulerLoop q a h (k + 1) x = eulerLoop q (a + h) h k (x + h • ouW q a x)`. -/
noncomputable def eulerLoop (q : EuclideanSpace ℝ (Fin d) → ℝ) (a h : ℝ) :
    ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)
  | 0, x => x
  | k + 1, x => eulerLoop q (a + h) h k (x + h • ouW q a x)

/-- Forward Euler flow from angle `a` to `b` in `N` equal steps. -/
noncomputable def eulerFlow (q : EuclideanSpace ℝ (Fin d) → ℝ) (a b : ℝ) (N : ℕ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if N = 0 then x else eulerLoop q a ((b - a) / (N : ℝ)) N x

/-- Limiting Euler flow from angle `a` to `π / 2`. -/
noncomputable def ouFlowFrom (q : EuclideanSpace ℝ (Fin d) → ℝ) (a : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  limUnder atTop fun n : ℕ => eulerFlow q a (Real.pi / 2) (2 ^ n) x

/-- Deterministic Kim–Milman reverse OU transport map `ouTransportMap q : ℝ^d → ℝ^d`. -/
noncomputable def ouTransportMap (q : EuclideanSpace ℝ (Fin d) → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ouFlowFrom q 0 x

lemma eulerLoop_disp {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (a h : ℝ) (k : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖eulerLoop q a h k x - x‖ ≤ (k : ℝ) * |h| := by
  induction k generalizing a x with
  | zero => simp [eulerLoop]
  | succ k ih =>
      unfold eulerLoop
      have h1 := ih (a + h) (x + h • ouW q a x)
      have h2 : ‖(x + h • ouW q a x) - x‖ ≤ |h| := by
        rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs]
        exact mul_le_of_le_one_right (abs_nonneg h) (ouW_norm_le hq a x)
      have htri : ‖eulerLoop q (a + h) h k (x + h • ouW q a x) - x‖ ≤
          ‖eulerLoop q (a + h) h k (x + h • ouW q a x) - (x + h • ouW q a x)‖ + ‖(x + h • ouW q a x) - x‖ := by
        have heq : eulerLoop q (a + h) h k (x + h • ouW q a x) - x =
            (eulerLoop q (a + h) h k (x + h • ouW q a x) - (x + h • ouW q a x)) + ((x + h • ouW q a x) - x) := by abel
        rw [heq]; exact norm_add_le _ _
      push_cast; linarith only [htri, h1, h2]

lemma eulerLoop_lip {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (a h : ℝ) (k : ℕ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)) :
    ‖eulerLoop q a h k x₁ - eulerLoop q a h k x₂‖ ≤ Real.exp (4 * K * (k : ℝ) * |h|) * ‖x₁ - x₂‖ := by
  induction k generalizing a x₁ x₂ with
  | zero => simp [eulerLoop]
  | succ k ih =>
      unfold eulerLoop
      have h1 := ih (a + h) (x₁ + h • ouW q a x₁) (x₂ + h • ouW q a x₂)
      have hstep : ‖(x₁ + h • ouW q a x₁) - (x₂ + h • ouW q a x₂)‖ ≤ (1 + 4 * K * |h|) * ‖x₁ - x₂‖ := by
        have heq : (x₁ + h • ouW q a x₁) - (x₂ + h • ouW q a x₂) = (x₁ - x₂) + h • (ouW q a x₁ - ouW q a x₂) := by module
        rw [heq]
        have hW : ‖h • (ouW q a x₁ - ouW q a x₂)‖ ≤ 4 * K * |h| * ‖x₁ - x₂‖ := by
          rw [norm_smul, Real.norm_eq_abs]
          calc |h| * ‖ouW q a x₁ - ouW q a x₂‖ ≤ |h| * (4 * K * ‖x₁ - x₂‖) :=
                mul_le_mul_of_nonneg_left (ouW_lip_x hq a x₁ x₂) (abs_nonneg h)
            _ = 4 * K * |h| * ‖x₁ - x₂‖ := by ring
        calc ‖(x₁ - x₂) + h • (ouW q a x₁ - ouW q a x₂)‖
            ≤ ‖x₁ - x₂‖ + ‖h • (ouW q a x₁ - ouW q a x₂)‖ := norm_add_le _ _
          _ ≤ ‖x₁ - x₂‖ + 4 * K * |h| * ‖x₁ - x₂‖ := by linarith
          _ = (1 + 4 * K * |h|) * ‖x₁ - x₂‖ := by ring
      have hexp : 1 + 4 * K * |h| ≤ Real.exp (4 * K * |h|) := by linarith [Real.add_one_le_exp (4 * K * |h|)]
      calc ‖eulerLoop q (a + h) h k (x₁ + h • ouW q a x₁) - eulerLoop q (a + h) h k (x₂ + h • ouW q a x₂)‖
          ≤ Real.exp (4 * K * (k : ℝ) * |h|) * ‖(x₁ + h • ouW q a x₁) - (x₂ + h • ouW q a x₂)‖ := h1
        _ ≤ Real.exp (4 * K * (k : ℝ) * |h|) * (Real.exp (4 * K * |h|) * ‖x₁ - x₂‖) :=
            mul_le_mul_of_nonneg_left (le_trans hstep (mul_le_mul_of_nonneg_right hexp (norm_nonneg _))) (Real.exp_pos _).le
        _ = Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * |h|) * ‖x₁ - x₂‖ := by
            rw [← mul_assoc, ← Real.exp_add]; congr 2; push_cast; ring

/-- Step-doubling bound: comparing `2k` half-steps of size `h/2` against `k` full steps of size `h`! -/
private lemma eulerLoop_double_diff {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {h : ℝ} (hh : 0 ≤ h) (a : ℝ) (k : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    ‖eulerLoop q a (h / 2) (2 * k) x - eulerLoop q a h k x‖ ≤
      (k : ℝ) * (K * (‖x‖ + Real.sqrt d + (k : ℝ) * h + 1) * h ^ 2) * Real.exp (4 * K * (k : ℝ) * h) := by
  induction k generalizing a x with
  | zero => simp [eulerLoop]
  | succ k ih =>
      have h2s : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      have hL : eulerLoop q a (h / 2) (2 * (k + 1)) x =
          eulerLoop q (a + h / 2 + h / 2) (h / 2) (2 * k)
            ((x + (h / 2) • ouW q a x) + (h / 2) • ouW q (a + h / 2) (x + (h / 2) • ouW q a x)) := by
        rw [h2s]; rfl
      have hR : eulerLoop q a h (k + 1) x = eulerLoop q (a + h) h k (x + h • ouW q a x) := rfl
      rw [hL, hR]
      set y₁ := x + (h / 2) • ouW q a x
      set y₂ := y₁ + (h / 2) • ouW q (a + h / 2) y₁
      set x₁ := x + h • ouW q a x
      have ha_eq : a + h / 2 + h / 2 = a + h := by ring
      rw [ha_eq]
      -- Triangle inequality: compare `eulerLoop (2k)` from `y₂` vs `x₁`, then `eulerLoop (2k)` vs `eulerLoop k` from `x₁`!
      have hstep_diff : ‖y₂ - x₁‖ ≤ K * (‖x‖ + Real.sqrt d + 1) * h ^ 2 := by
        have heq : y₂ - x₁ = (h / 2) • (ouW q (a + h / 2) y₁ - ouW q a x) := by
          dsimp [y₂, y₁, x₁]; module
        rw [heq, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
        have htri : ‖ouW q (a + h / 2) y₁ - ouW q a x‖ ≤
            ‖ouW q (a + h / 2) y₁ - ouW q (a + h / 2) x‖ + ‖ouW q (a + h / 2) x - ouW q a x‖ := by
          have : ouW q (a + h / 2) y₁ - ouW q a x =
              (ouW q (a + h / 2) y₁ - ouW q (a + h / 2) x) + (ouW q (a + h / 2) x - ouW q a x) := by abel
          rw [this]; exact norm_add_le _ _
        have hdx : ‖y₁ - x‖ ≤ h / 2 := by
          dsimp [y₁]; rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
          exact mul_le_of_le_one_right (by linarith) (ouW_norm_le hq a x)
        have ha1 : ‖ouW q (a + h / 2) y₁ - ouW q (a + h / 2) x‖ ≤ 2 * K * h := by
          calc _ ≤ 4 * K * ‖y₁ - x‖ := ouW_lip_x hq (a + h / 2) y₁ x
            _ ≤ 4 * K * (h / 2) := mul_le_mul_of_nonneg_left hdx (by linarith [hq.1])
            _ = 2 * K * h := by ring
        have ha2 : ‖ouW q (a + h / 2) x - ouW q a x‖ ≤ 2 * K * (‖x‖ + Real.sqrt d) * h := by
          have := ouW_lip_theta hq (a + h / 2) a x
          rw [add_sub_cancel_left, abs_of_nonneg (by linarith)] at this
          linarith only [this, show 4 * K * (‖x‖ + Real.sqrt d) * (h / 2) = 2 * K * (‖x‖ + Real.sqrt d) * h by ring]
        calc (h / 2) * ‖ouW q (a + h / 2) y₁ - ouW q a x‖
            ≤ (h / 2) * (2 * K * h + 2 * K * (‖x‖ + Real.sqrt d) * h) :=
              mul_le_mul_of_nonneg_left (by linarith only [htri, ha1, ha2]) (by linarith)
          _ = K * (‖x‖ + Real.sqrt d + 1) * h ^ 2 := by ring
      have hlip_part : ‖eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) (h / 2) (2 * k) x₁‖ ≤
          Real.exp (4 * K * (k : ℝ) * h) * (K * (‖x‖ + Real.sqrt d + 1) * h ^ 2) := by
        have hlip := eulerLoop_lip hq (a + h) (h / 2) (2 * k) y₂ x₁
        have heq_e : 4 * K * ((2 * k : ℕ) : ℝ) * |h / 2| = 4 * K * (k : ℝ) * h := by
          rw [abs_of_nonneg (by linarith)]; push_cast; ring
        rw [heq_e] at hlip
        exact le_trans hlip (mul_le_mul_of_nonneg_left hstep_diff (Real.exp_pos _).le)
      have hx1_norm : ‖x₁‖ ≤ ‖x‖ + h := by
        dsimp [x₁]
        have hW : ‖h • ouW q a x‖ ≤ h := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hh]
          exact mul_le_of_le_one_right hh (ouW_norm_le hq a x)
        linarith only [norm_add_le x (h • ouW q a x), hW]
      have hih := ih (a + h) x₁
      have htri : ‖eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) h k x₁‖ ≤
          ‖eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) (h / 2) (2 * k) x₁‖ +
          ‖eulerLoop q (a + h) (h / 2) (2 * k) x₁ - eulerLoop q (a + h) h k x₁‖ := by
        have heq : eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) h k x₁ =
            (eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) (h / 2) (2 * k) x₁) +
            (eulerLoop q (a + h) (h / 2) (2 * k) x₁ - eulerLoop q (a + h) h k x₁) := by abel
        rw [heq]; exact norm_add_le _ _
      have hexp_mono : Real.exp (4 * K * (k : ℝ) * h) ≤ Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * h) := by
        refine Real.exp_le_exp.mpr ?_
        have : 0 ≤ 4 * K * h := mul_nonneg (mul_nonneg (by norm_num) hq.1) hh
        push_cast; linarith
      have hC_ge : K * (‖x‖ + Real.sqrt d + 1) * h ^ 2 ≤ K * (‖x‖ + Real.sqrt d + ((k + 1 : ℕ) : ℝ) * h + 1) * h ^ 2 := by
        have hkh : 0 ≤ ((k + 1 : ℕ) : ℝ) * h := mul_nonneg (Nat.cast_nonneg _) hh
        have hKh2 : 0 ≤ K * h ^ 2 := mul_nonneg hq.1 (sq_nonneg h)
        nlinarith only [hkh, hKh2]
      have hC_ih : K * (‖x₁‖ + Real.sqrt d + (k : ℝ) * h + 1) * h ^ 2 ≤
          K * (‖x‖ + Real.sqrt d + ((k + 1 : ℕ) : ℝ) * h + 1) * h ^ 2 := by
        have hKh2 : 0 ≤ K * h ^ 2 := mul_nonneg hq.1 (sq_nonneg h)
        have hstep_n : ‖x₁‖ + (k : ℝ) * h ≤ ‖x‖ + ((k + 1 : ℕ) : ℝ) * h := by push_cast; linarith only [hx1_norm]
        nlinarith only [hstep_n, hKh2]
      have hsum_bd : Real.exp (4 * K * (k : ℝ) * h) * (K * (‖x‖ + Real.sqrt d + 1) * h ^ 2) +
          (k : ℝ) * (K * (‖x₁‖ + Real.sqrt d + (k : ℝ) * h + 1) * h ^ 2) * Real.exp (4 * K * (k : ℝ) * h) ≤
          ((k + 1 : ℕ) : ℝ) * (K * (‖x‖ + Real.sqrt d + ((k + 1 : ℕ) : ℝ) * h + 1) * h ^ 2) *
            Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * h) := by
        have hK := hq.1
        have hA : Real.exp (4 * K * (k : ℝ) * h) * (K * (‖x‖ + Real.sqrt d + 1) * h ^ 2) ≤
            (K * (‖x‖ + Real.sqrt d + ((k + 1 : ℕ) : ℝ) * h + 1) * h ^ 2) *
              Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * h) := by
          rw [mul_comm (Real.exp _)]
          exact mul_le_mul hC_ge hexp_mono (Real.exp_pos _).le (by positivity)
        have hB : (k : ℝ) * (K * (‖x₁‖ + Real.sqrt d + (k : ℝ) * h + 1) * h ^ 2) * Real.exp (4 * K * (k : ℝ) * h) ≤
            (k : ℝ) * (K * (‖x‖ + Real.sqrt d + ((k + 1 : ℕ) : ℝ) * h + 1) * h ^ 2) *
              Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * h) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hC_ih (Nat.cast_nonneg k)) hexp_mono (Real.exp_pos _).le (by positivity)
        push_cast at hA hB ⊢
        linarith only [hA, hB]
      change ‖eulerLoop q (a + h) (h / 2) (2 * k) y₂ - eulerLoop q (a + h) h k x₁‖ ≤ _
      linarith only [htri, hlip_part, hih, hsum_bd]

/-- Dyadic Euler sequence `n ↦ eulerFlow q a b (2^n) x` is Cauchy, hence converges for EVERY `x`! -/
theorem tendsto_eulerFlow_pow_two {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {a b : ℝ} (hab : a ≤ b) (x : EuclideanSpace ℝ (Fin d)) :
    Tendsto (fun n : ℕ => eulerFlow q a b (2 ^ n) x) atTop
      (nhds (limUnder atTop fun n : ℕ => eulerFlow q a b (2 ^ n) x)) := by
  have hcauchy : CauchySeq (fun n : ℕ => eulerFlow q a b (2 ^ n) x) := by
    let C : ℝ := K * (‖x‖ + Real.sqrt d + (b - a) + 1) * (b - a) ^ 2 * Real.exp (4 * K * (b - a))
    have hK := hq.1
    have hC_nn : 0 ≤ C := by dsimp [C]; have := sub_nonneg.mpr hab; positivity
    refine cauchySeq_of_le_geometric (1 / 2) C (by norm_num) fun n => ?_
    rw [dist_eq_norm, norm_sub_rev]
    unfold eulerFlow
    have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
    have h2s : (2 : ℕ) ^ (n + 1) ≠ 0 := pow_ne_zero (n + 1) (by norm_num)
    simp only [h2n, h2s, ↓reduceIte]
    have hpow : (2 : ℕ) ^ (n + 1) = 2 * 2 ^ n := by rw [pow_succ, mul_comm]
    rw [hpow]
    have hh : (b - a) / ((2 * 2 ^ n : ℕ) : ℝ) = ((b - a) / ((2 ^ n : ℕ) : ℝ)) / 2 := by push_cast; ring
    rw [hh]
    have hstep := eulerLoop_double_diff hq (h := (b - a) / ((2 ^ n : ℕ) : ℝ))
      (div_nonneg (sub_nonneg.mpr hab) (Nat.cast_nonneg (2 ^ n))) a (2 ^ n) x
    have hcancel : ((2 ^ n : ℕ) : ℝ) * ((b - a) / ((2 ^ n : ℕ) : ℝ)) = b - a :=
      mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr h2n)
    rw [show 4 * K * ((2 ^ n : ℕ) : ℝ) * ((b - a) / ((2 ^ n : ℕ) : ℝ)) =
        4 * K * (((2 ^ n : ℕ) : ℝ) * ((b - a) / ((2 ^ n : ℕ) : ℝ))) by ring, hcancel] at hstep
    have heq_rhs : ((2 ^ n : ℕ) : ℝ) * (K * (‖x‖ + Real.sqrt d + (b - a) + 1) *
        ((b - a) / ((2 ^ n : ℕ) : ℝ)) ^ 2) * Real.exp (4 * K * (b - a)) = C * (1 / 2) ^ n := by
      dsimp [C]
      have h2pos : ((2 ^ n : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h2n
      rw [one_div, inv_pow, div_pow]
      push_cast at h2pos ⊢
      field_simp [h2pos]
    rwa [heq_rhs] at hstep
  obtain ⟨y, hy⟩ := cauchySeq_tendsto_of_complete hcauchy
  rwa [hy.limUnder_eq]

/-- Pointwise dimension-free displacement bound: `‖ouTransportMap q x - x‖ ≤ π / 2`. -/
theorem ouTransportMap_disp {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouTransportMap q x - x‖ ≤ Real.pi / 2 := by
  have ht := tendsto_eulerFlow_pow_two hq (show (0 : ℝ) ≤ Real.pi / 2 by positivity) x
  have hnorm : Tendsto (fun n : ℕ => ‖eulerFlow q 0 (Real.pi / 2) (2 ^ n) x - x‖) atTop
      (nhds ‖ouTransportMap q x - x‖) :=
    (ht.sub tendsto_const_nhds).norm
  refine le_of_tendsto hnorm (Filter.Eventually.of_forall fun n => ?_)
  unfold eulerFlow
  have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
  simp only [h2n, ↓reduceIte]
  have h1 := eulerLoop_disp hq 0 ((Real.pi / 2 - 0) / ((2 ^ n : ℕ) : ℝ)) (2 ^ n) x
  rw [sub_zero] at h1 ⊢
  rw [abs_of_nonneg (by positivity), mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr h2n)] at h1
  exact h1

/-- Comparison of `eulerFlow q 0 (π/2) N` and `eulerFlow q ε (π/2) N` for `0 ≤ ε ≤ π/2`! -/
private lemma eulerLoop_start_shift {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {a₁ a₂ h₁ h₂ ε : ℝ} (hh₁ : 0 ≤ h₁) (hh₂ : 0 ≤ h₂) (hε : 0 ≤ ε) (k : ℕ)
    (hθ : ∀ j : ℕ, j < k → |(a₁ + (j : ℝ) * h₁) - (a₂ + (j : ℝ) * h₂)| ≤ ε)
    (x₁ x₂ : EuclideanSpace ℝ (Fin d)) :
    ‖eulerLoop q a₁ h₁ k x₁ - eulerLoop q a₂ h₂ k x₂‖ ≤
      Real.exp (4 * K * (k : ℝ) * h₁) *
        (‖x₁ - x₂‖ + (k : ℝ) * (|h₁ - h₂| + 4 * K * h₂ * (‖x₂‖ + (k : ℝ) * h₂ + Real.sqrt d) * ε)) := by
  induction k generalizing a₁ a₂ x₁ x₂ with
  | zero => simp [eulerLoop]
  | succ k ih =>
      unfold eulerLoop
      set y₁ := x₁ + h₁ • ouW q a₁ x₁
      set y₂ := x₂ + h₂ • ouW q a₂ x₂
      have hθ0 : |a₁ - a₂| ≤ ε := by simpa using hθ 0 (Nat.zero_lt_succ k)
      have hθ' : ∀ j : ℕ, j < k → |(a₁ + h₁ + (j : ℝ) * h₁) - (a₂ + h₂ + (j : ℝ) * h₂)| ≤ ε := fun j hj => by
        have h := hθ (j + 1) (Nat.succ_lt_succ hj)
        push_cast at h
        rwa [show a₁ + ((j : ℝ) + 1) * h₁ = a₁ + h₁ + (j : ℝ) * h₁ by ring,
             show a₂ + ((j : ℝ) + 1) * h₂ = a₂ + h₂ + (j : ℝ) * h₂ by ring] at h
      have hih := ih hθ' y₁ y₂
      have hy₂_norm : ‖y₂‖ ≤ ‖x₂‖ + h₂ := by
        dsimp [y₂]
        have hW : ‖h₂ • ouW q a₂ x₂‖ ≤ h₂ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hh₂]
          exact mul_le_of_le_one_right hh₂ (ouW_norm_le hq a₂ x₂)
        linarith only [norm_add_le x₂ (h₂ • ouW q a₂ x₂), hW]
      have hK := hq.1
      have hstep : ‖y₁ - y₂‖ ≤ (1 + 4 * K * h₁) * ‖x₁ - x₂‖ +
          (|h₁ - h₂| + 4 * K * h₂ * (‖x₂‖ + Real.sqrt d) * ε) := by
        have hsp : y₁ - y₂ = (x₁ - x₂) + h₁ • (ouW q a₁ x₁ - ouW q a₁ x₂) +
            (h₁ - h₂) • ouW q a₁ x₂ + h₂ • (ouW q a₁ x₂ - ouW q a₂ x₂) := by dsimp [y₁, y₂]; module
        rw [hsp]
        have h1 : ‖h₁ • (ouW q a₁ x₁ - ouW q a₁ x₂)‖ ≤ 4 * K * h₁ * ‖x₁ - x₂‖ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hh₁]
          calc h₁ * ‖ouW q a₁ x₁ - ouW q a₁ x₂‖ ≤ h₁ * (4 * K * ‖x₁ - x₂‖) :=
                mul_le_mul_of_nonneg_left (ouW_lip_x hq a₁ x₁ x₂) hh₁
            _ = 4 * K * h₁ * ‖x₁ - x₂‖ := by ring
        have h2 : ‖(h₁ - h₂) • ouW q a₁ x₂‖ ≤ |h₁ - h₂| := by
          rw [norm_smul, Real.norm_eq_abs]
          exact mul_le_of_le_one_right (abs_nonneg _) (ouW_norm_le hq a₁ x₂)
        have h3 : ‖h₂ • (ouW q a₁ x₂ - ouW q a₂ x₂)‖ ≤ 4 * K * h₂ * (‖x₂‖ + Real.sqrt d) * ε := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hh₂]
          calc h₂ * ‖ouW q a₁ x₂ - ouW q a₂ x₂‖
              ≤ h₂ * (4 * K * (‖x₂‖ + Real.sqrt d) * |a₁ - a₂|) :=
                mul_le_mul_of_nonneg_left (ouW_lip_theta hq a₁ a₂ x₂) hh₂
            _ ≤ h₂ * (4 * K * (‖x₂‖ + Real.sqrt d) * ε) :=
                mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hθ0 (by positivity)) hh₂
            _ = 4 * K * h₂ * (‖x₂‖ + Real.sqrt d) * ε := by ring
        have htri : ‖(x₁ - x₂) + h₁ • (ouW q a₁ x₁ - ouW q a₁ x₂) + (h₁ - h₂) • ouW q a₁ x₂ +
            h₂ • (ouW q a₁ x₂ - ouW q a₂ x₂)‖ ≤
            ‖x₁ - x₂‖ + ‖h₁ • (ouW q a₁ x₁ - ouW q a₁ x₂)‖ + ‖(h₁ - h₂) • ouW q a₁ x₂‖ +
            ‖h₂ • (ouW q a₁ x₂ - ouW q a₂ x₂)‖ :=
          le_trans (norm_add_le _ _) (add_le_add (le_trans (norm_add_le _ _) (add_le_add (norm_add_le _ _) le_rfl)) le_rfl)
        linarith only [htri, h1, h2, h3]
      have hexp1 : 1 + 4 * K * h₁ ≤ Real.exp (4 * K * h₁) := by linarith [Real.add_one_le_exp (4 * K * h₁)]
      have hexp_ge1 : (1 : ℝ) ≤ Real.exp (4 * K * h₁) := Real.one_le_exp (by positivity)
      set δ := |h₁ - h₂| + 4 * K * h₂ * (‖x₂‖ + ((k + 1 : ℕ) : ℝ) * h₂ + Real.sqrt d) * ε
      have hδ_nn : 0 ≤ δ := by dsimp [δ]; positivity
      have hδ_step : |h₁ - h₂| + 4 * K * h₂ * (‖x₂‖ + Real.sqrt d) * ε ≤ δ := by
        dsimp [δ]
        have : 0 ≤ 4 * K * h₂ * (((k + 1 : ℕ) : ℝ) * h₂) * ε := by positivity
        linarith
      have hδ_ih : |h₁ - h₂| + 4 * K * h₂ * (‖y₂‖ + (k : ℝ) * h₂ + Real.sqrt d) * ε ≤ δ := by
        dsimp [δ]
        have hny : ‖y₂‖ + (k : ℝ) * h₂ ≤ ‖x₂‖ + ((k + 1 : ℕ) : ℝ) * h₂ := by push_cast; linarith only [hy₂_norm]
        have hfac : 0 ≤ 4 * K * h₂ * ε := by positivity
        nlinarith only [hny, hfac]
      have hcomb : ‖y₁ - y₂‖ + (k : ℝ) * (|h₁ - h₂| + 4 * K * h₂ * (‖y₂‖ + (k : ℝ) * h₂ + Real.sqrt d) * ε) ≤
          Real.exp (4 * K * h₁) * (‖x₁ - x₂‖ + ((k + 1 : ℕ) : ℝ) * δ) := by
        have hA : (1 + 4 * K * h₁) * ‖x₁ - x₂‖ ≤ Real.exp (4 * K * h₁) * ‖x₁ - x₂‖ :=
          mul_le_mul_of_nonneg_right hexp1 (norm_nonneg _)
        have hB : δ + (k : ℝ) * δ ≤ Real.exp (4 * K * h₁) * (((k + 1 : ℕ) : ℝ) * δ) := by
          have heq : δ + (k : ℝ) * δ = ((k + 1 : ℕ) : ℝ) * δ := by push_cast; ring
          rw [heq]; exact le_mul_of_one_le_left (mul_nonneg (Nat.cast_nonneg _) hδ_nn) hexp_ge1
        have hC : (k : ℝ) * (|h₁ - h₂| + 4 * K * h₂ * (‖y₂‖ + (k : ℝ) * h₂ + Real.sqrt d) * ε) ≤ (k : ℝ) * δ :=
          mul_le_mul_of_nonneg_left hδ_ih (Nat.cast_nonneg k)
        linarith only [hstep, hδ_step, hA, hB, hC]
      calc ‖eulerLoop q (a₁ + h₁) h₁ k y₁ - eulerLoop q (a₂ + h₂) h₂ k y₂‖
          ≤ Real.exp (4 * K * (k : ℝ) * h₁) * (Real.exp (4 * K * h₁) * (‖x₁ - x₂‖ + ((k + 1 : ℕ) : ℝ) * δ)) :=
            le_trans hih (mul_le_mul_of_nonneg_left hcomb (Real.exp_pos _).le)
        _ = Real.exp (4 * K * ((k + 1 : ℕ) : ℝ) * h₁) * (‖x₁ - x₂‖ + ((k + 1 : ℕ) : ℝ) * δ) := by
            rw [← mul_assoc, ← Real.exp_add]; congr 2; push_cast; ring

/-- Continuity in the initial angle `ε ↓ 0`: `‖ouTransportMap q x - ouFlowFrom q ε x‖ ≤ C_x * ε`! -/
lemma ouTransportMap_sub_ouFlowFrom_le {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {ε : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ Real.pi / 2) (x : EuclideanSpace ℝ (Fin d)) :
    ‖ouTransportMap q x - ouFlowFrom q ε x‖ ≤
      Real.exp (2 * Real.pi * K) * (1 + 2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d)) * ε := by
  have ht0 := tendsto_eulerFlow_pow_two hq (show (0 : ℝ) ≤ Real.pi / 2 by positivity) x
  have htε := tendsto_eulerFlow_pow_two hq hε1 x
  have hnorm : Tendsto (fun n : ℕ => ‖eulerFlow q 0 (Real.pi / 2) (2 ^ n) x - eulerFlow q ε (Real.pi / 2) (2 ^ n) x‖)
      atTop (nhds ‖ouTransportMap q x - ouFlowFrom q ε x‖) :=
    (ht0.sub htε).norm
  refine le_of_tendsto hnorm (Filter.Eventually.of_forall fun n => ?_)
  unfold eulerFlow
  have hK := hq.1
  have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
  have h2pos : (0 : ℝ) < ((2 ^ n : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero h2n)
  simp only [h2n, ↓reduceIte]
  set N := ((2 ^ n : ℕ) : ℝ)
  set h₁ := (Real.pi / 2 - 0) / N
  set h₂ := (Real.pi / 2 - ε) / N
  have hh₁ : 0 ≤ h₁ := by dsimp [h₁]; rw [sub_zero]; positivity
  have hh₂ : 0 ≤ h₂ := div_nonneg (sub_nonneg.mpr hε1) h2pos.le
  have hθ : ∀ j : ℕ, j < 2 ^ n → |(0 + (j : ℝ) * h₁) - (ε + (j : ℝ) * h₂)| ≤ ε := fun j hj => by
    have heq : (0 + (j : ℝ) * h₁) - (ε + (j : ℝ) * h₂) = -(ε * (1 - (j : ℝ) / N)) := by
      dsimp [h₁, h₂]; field_simp [h2pos.ne']; ring
    rw [heq, abs_neg, abs_mul, abs_of_nonneg hε0]
    have hj_le : (j : ℝ) / N ≤ 1 := by
      rw [div_le_one h2pos]; dsimp [N]; exact_mod_cast hj.le
    rw [abs_of_nonneg (by linarith)]
    exact mul_le_of_le_one_right hε0 (by linarith [div_nonneg (Nat.cast_nonneg j) h2pos.le])
  have h1 := eulerLoop_start_shift hq hh₁ hh₂ hε0 (2 ^ n) hθ x x
  rw [sub_self, norm_zero, zero_add] at h1
  have hNh₁ : N * h₁ = Real.pi / 2 := by dsimp [h₁]; rw [sub_zero, mul_div_cancel₀ _ h2pos.ne']
  have hNh₂ : N * h₂ = Real.pi / 2 - ε := mul_div_cancel₀ _ h2pos.ne'
  have hdh : N * |h₁ - h₂| = ε := by
    have : h₁ - h₂ = ε / N := by dsimp [h₁, h₂]; ring
    rw [this, abs_of_nonneg (div_nonneg hε0 h2pos.le), mul_div_cancel₀ _ h2pos.ne']
  have hterm : N * (|h₁ - h₂| + 4 * K * h₂ * (‖x‖ + N * h₂ + Real.sqrt d) * ε) ≤
      (1 + 2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d)) * ε := by
    rw [mul_add, hdh, hNh₂]
    have hmul : N * (4 * K * h₂ * (‖x‖ + (Real.pi / 2 - ε) + Real.sqrt d) * ε) =
        4 * K * (N * h₂) * (‖x‖ + (Real.pi / 2 - ε) + Real.sqrt d) * ε := by ring
    rw [hmul, hNh₂]
    have hle1 : Real.pi / 2 - ε ≤ Real.pi / 2 := by linarith
    have hle2 : 4 * K * (Real.pi / 2 - ε) ≤ 2 * Real.pi * K := by nlinarith [hq.1, hε0]
    have hle3 : ‖x‖ + (Real.pi / 2 - ε) + Real.sqrt d ≤ ‖x‖ + Real.pi / 2 + Real.sqrt d := by linarith
    have hprod : 4 * K * (Real.pi / 2 - ε) * (‖x‖ + (Real.pi / 2 - ε) + Real.sqrt d) ≤
        2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d) :=
      mul_le_mul hle2 hle3 (by positivity) (by nlinarith [hq.1, Real.pi_pos])
    nlinarith only [hprod, hε0]
  have hexp_eq : 4 * K * N * h₁ = 2 * Real.pi * K := by
    rw [show 4 * K * N * h₁ = 4 * K * (N * h₁) by ring, hNh₁]; ring
  rw [hexp_eq] at h1
  calc _ ≤ Real.exp (2 * Real.pi * K) * ((1 + 2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d)) * ε) :=
        le_trans h1 (mul_le_mul_of_nonneg_left hterm (Real.exp_pos _).le)
    _ = Real.exp (2 * Real.pi * K) * (1 + 2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d)) * ε := by ring

end EulerFlow

/-! ### Part 5: `C^{1,1}` Regularity of `ouW` on `[ε, π / 2]` and Backward Euler Pushforward -/

section Pushforward

/-- Exact Fréchet derivative of `ouG q θ` in `x` for `sin θ ≠ 0`:
`(ouGDeriv q θ x) v = (cos θ / sin θ) • ∑ i, (∫ (q - 1) (w_i ⟨v, w⟩ - v_i) dγ) • e_i`. -/
private noncomputable def ouGDeriv (q : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) :=
  (Real.cos θ / Real.sin θ) • ∑ i : Fin d,
    ((innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
        inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
      (ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight
        (EuclideanSpace.single i (1 : ℝ))

/-- Exact Fréchet derivative of `ouW q θ` in `x` for `sin θ ≠ 0`. -/
private noncomputable def ouWDeriv (q : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) :=
  -(ouQ q θ x)⁻¹ • ouGDeriv q θ x +
    ((ouQ q θ x) ^ 2)⁻¹ • ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x)).smulRight (ouG q θ x)

private lemma hasFDerivAt_ouQ {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {θ : ℝ} (hsin : Real.sin θ ≠ 0) (x : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (ouQ q θ) ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x)) x := by
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun y => q (Real.sin θ • y) - 1
  have hφ : HasPolyGrowth φ :=
    hasPolyGrowth_of_bounded (φ := φ)
      ((hq.continuous.comp (continuous_const_smul (Real.sin θ))).sub continuous_const).measurable
      (C := 1 / 2) (by norm_num) fun y => by
        dsimp [φ]; have hqy := hq.2.1 (Real.sin θ • y)
        exact abs_le.mpr ⟨by linarith [hqy.1], by linarith [hqy.2]⟩
  let α : ℝ := Real.cos θ / Real.sin θ
  have heq : ouQ q θ = fun z => 1 + gaussSmooth φ (α • z) := funext fun z => by
    unfold ouQ gaussSmooth; dsimp [φ, α]
    have hsm : ∀ w : EuclideanSpace ℝ (Fin d), Real.sin θ • ((Real.cos θ / Real.sin θ) • z + w) =
        Real.cos θ • z + Real.sin θ • w := fun w => by
      rw [smul_add, smul_smul, mul_div_cancel₀ _ hsin]
    simp_rw [hsm]
    rw [integral_sub (hq.integrable_comp θ z) (integrable_const 1)]
    simp
  have hlin : HasFDerivAt (fun z : EuclideanSpace ℝ (Fin d) => α • z) (α • ContinuousLinearMap.id ℝ _) x :=
    (hasFDerivAt_id x).const_smul α
  have hcomp := (hasFDerivAt_gaussSmooth hφ (α • x)).comp x hlin
  have hadd := (hasFDerivAt_const (1 : ℝ) x).add hcomp
  rw [heq]
  refine hadd.congr_fderiv ?_
  ext v
  have hG_eq : gaussGrad φ (α • x) = ouG q θ x := by
    unfold gaussGrad ouG; dsimp [φ, α]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [smul_add, smul_smul, mul_div_cancel₀ _ hsin]
  rw [hG_eq]
  simp only [zero_add, ContinuousLinearMap.comp_apply, smul_apply,
    ContinuousLinearMap.id_apply, innerSL_apply_apply, real_inner_smul_right, smul_eq_mul]
  dsimp [α]

private lemma hasFDerivAt_ouG {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {θ : ℝ} (hsin : Real.sin θ ≠ 0) (x : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (ouG q θ) (ouGDeriv q θ x) x := by
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun y => q (Real.sin θ • y) - 1
  have hφ : HasPolyGrowth φ :=
    hasPolyGrowth_of_bounded (φ := φ)
      ((hq.continuous.comp (continuous_const_smul (Real.sin θ))).sub continuous_const).measurable
      (C := 1 / 2) (by norm_num) fun y => by
        dsimp [φ]; have hqy := hq.2.1 (Real.sin θ • y)
        exact abs_le.mpr ⟨by linarith [hqy.1], by linarith [hqy.2]⟩
  let α : ℝ := Real.cos θ / Real.sin θ
  have hsm : ∀ (z w : EuclideanSpace ℝ (Fin d)), Real.sin θ • (α • z + w) = Real.cos θ • z + Real.sin θ • w := fun z w => by
    dsimp [α]; rw [smul_add, smul_smul, mul_div_cancel₀ _ hsin]
  have hcoord : ∀ i : Fin d,
      HasFDerivAt (fun z => inner ℝ (ouG q θ z) (EuclideanSpace.single i (1 : ℝ)))
        (α • (innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d) -
          (ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ)))) x := fun i => by
    have hfun : (fun z => inner ℝ (ouG q θ z) (EuclideanSpace.single i (1 : ℝ))) =
        fun z => inner ℝ (gaussGrad φ (α • z)) (EuclideanSpace.single i (1 : ℝ)) := funext fun z => by
      congr 1; unfold ouG gaussGrad; dsimp [φ]; simp_rw [hsm]
    rw [hfun]
    have hlin : HasFDerivAt (fun z : EuclideanSpace ℝ (Fin d) => α • z) (α • ContinuousLinearMap.id ℝ _) x :=
      (hasFDerivAt_id x).const_smul α
    have hc := (hasFDerivAt_gaussGrad_inner hφ (α • x) (EuclideanSpace.single i (1 : ℝ))).comp x hlin
    refine hc.congr_fderiv ?_
    ext v
    have hQ_eq : gaussSmooth φ (α • x) = ouQ q θ x - 1 := by
      unfold gaussSmooth ouQ; dsimp [φ]; simp_rw [hsm]
      rw [integral_sub (hq.integrable_comp θ x) (integrable_const 1)]; simp
    have hint_eq : (∫ w, (φ (α • x + w) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d) =
        ∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d := by
      dsimp [φ]; simp_rw [hsm]
    rw [hQ_eq, hint_eq]
    simp only [ContinuousLinearMap.comp_apply, smul_apply, sub_apply, ContinuousLinearMap.id_apply,
      innerSL_apply_apply, real_inner_smul_right, smul_eq_mul]
    ring
  have hsum_fn : ouG q θ = ∑ i : Fin d, fun z =>
      inner ℝ (ouG q θ z) (EuclideanSpace.single i (1 : ℝ)) • EuclideanSpace.single i (1 : ℝ) := funext fun z => by
    ext j
    have hsum_lp : (∑ i : Fin d, inner ℝ (ouG q θ z) (EuclideanSpace.single i (1 : ℝ)) • EuclideanSpace.single i (1 : ℝ)).ofLp j =
        ∑ i : Fin d, (inner ℝ (ouG q θ z) (EuclideanSpace.single i (1 : ℝ)) • EuclideanSpace.single i (1 : ℝ)).ofLp j := by
      exact map_sum (EuclideanSpace.proj j) _ _
    rw [Finset.sum_apply, hsum_lp]
    simp only [PiLp.smul_apply, smul_eq_mul, EuclideanSpace.inner_single_right, conj_trivial, one_mul]
    have hsing : ∀ i : Fin d, (EuclideanSpace.single i (1 : ℝ)).ofLp j = if j = i then 1 else 0 := fun i => by
      simp [EuclideanSpace.single]
    simp only [hsing, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  rw [hsum_fn]
  have hsum_fd := HasFDerivAt.sum (u := (Finset.univ : Finset (Fin d))) fun i _ =>
    (hcoord i).smul_const (EuclideanSpace.single i (1 : ℝ))
  refine hsum_fd.congr_fderiv ?_
  ext v
  unfold ouGDeriv
  dsimp only [α]
  simp only [sum_apply, smul_apply, ContinuousLinearMap.smulRight_apply,
    Finset.smul_sum, smul_smul, smul_eq_mul]

private lemma hasFDerivAt_ouW {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {θ : ℝ} (hsin : Real.sin θ ≠ 0) (x : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (ouW q θ) (ouWDeriv q θ x) x := by
  have hQ_pos : 0 < ouQ q θ x := by linarith [(ouQ_bounds hq θ x).1]
  have hinv_fd : HasFDerivAt (fun z => -(ouQ q θ z)⁻¹)
      (((ouQ q θ x) ^ 2)⁻¹ • ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x))) x := by
    have h1 := ((hasDerivAt_inv hQ_pos.ne').comp_hasFDerivAt x (hasFDerivAt_ouQ hq hsin x)).neg
    refine h1.congr_fderiv ?_
    ext v; simp only [neg_apply, smul_apply, innerSL_apply_apply, smul_eq_mul]; ring
  have hmul := hinv_fd.smul (hasFDerivAt_ouG hq hsin x)
  unfold ouW
  refine hmul.congr_fderiv ?_
  ext v i; unfold ouWDeriv
  simp only [add_apply, smul_apply, ContinuousLinearMap.smulRight_apply, smul_eq_mul,
    PiLp.add_apply, PiLp.smul_apply]
  ring

/-- Uniform `C^{1,1}` operator-norm and Lipschitz bounds on `ouWDeriv q θ x` for `θ ∈ [ε, π / 2]`. -/
private lemma ouWDeriv_bounds {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ Real.pi / 2) :
    ∃ M₁ M₂ : ℝ, 0 ≤ M₁ ∧ 0 ≤ M₂ ∧
      (∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x, ‖ouWDeriv q θ x‖ ≤ M₁) ∧
      (∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x₁ x₂, ‖ouWDeriv q θ x₁ - ouWDeriv q θ x₂‖ ≤ M₂ * ‖x₁ - x₂‖) := by
  have hsin_eps : 0 < Real.sin ε := Real.sin_pos_of_pos_of_lt_pi hε0 (by linarith [Real.pi_pos])
  have hsin_ge : ∀ θ ∈ Set.Icc ε (Real.pi / 2), Real.sin ε ≤ Real.sin θ := fun θ hθ =>
    Real.sin_le_sin_of_le_of_le_pi_div_two (by linarith [hε0, Real.pi_pos]) hθ.2 hθ.1
  have hα_bd : ∀ θ ∈ Set.Icc ε (Real.pi / 2), |Real.cos θ / Real.sin θ| ≤ (Real.sin ε)⁻¹ := fun θ hθ => by
    have hs : 0 < Real.sin θ := lt_of_lt_of_le hsin_eps (hsin_ge θ hθ)
    rw [abs_div, abs_of_pos hs, div_eq_mul_inv]
    exact mul_le_of_le_one_left (inv_nonneg.mpr hs.le) (Real.abs_cos_le_one θ) |>.trans
      (inv_anti₀ hsin_eps (hsin_ge θ hθ))
  have hint_w2 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ 2) (stdGauss d) :=
    stdGauss_integrable_norm_pow d 2
  have hK := hq.1
  have hnorm_single : ∀ i : Fin d, ‖EuclideanSpace.single i (1 : ℝ)‖ = 1 := fun i => by
    have hsq : ‖EuclideanSpace.single i (1 : ℝ)‖ ^ 2 = 1 := by
      rw [EuclideanSpace.norm_sq_eq]
      have h1 : ∀ j : Fin d, ‖(EuclideanSpace.single i (1 : ℝ)) j‖ ^ 2 = if j = i then 1 else 0 := fun j => by
        simp [EuclideanSpace.single]
      simp only [h1, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have h := congrArg Real.sqrt hsq
    rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] at h
    exact h
  have hinnerSL_norm : ∀ v : EuclideanSpace ℝ (Fin d), ‖innerSL ℝ v‖ ≤ ‖v‖ := fun v =>
    ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg v) fun w => abs_real_inner_le_norm v w
  have hG_int : ∀ θ x (i : Fin d), Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
      ((q (Real.cos θ • x + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w) (stdGauss d) :=
    fun θ x i => by
      refine Integrable.mono' (hint_w2.const_mul (1 / 2 : ℝ))
        ((((hq.continuous.comp (continuous_const.add (continuous_const_smul (Real.sin θ)))).sub continuous_const).mul
          (innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).continuous).smul continuous_id).aestronglyMeasurable ?_
      filter_upwards with w
      rw [norm_smul, Real.norm_eq_abs, abs_mul]
      have hqw := hq.2.1 (Real.cos θ • x + Real.sin θ • w)
      have h1 : |q (Real.cos θ • x + Real.sin θ • w) - 1| ≤ 1 / 2 :=
        abs_le.mpr ⟨by linarith [hqw.1], by linarith [hqw.2]⟩
      have h2 : |inner ℝ (EuclideanSpace.single i (1 : ℝ)) w| ≤ ‖w‖ := by
        simpa [hnorm_single i] using abs_real_inner_le_norm (EuclideanSpace.single i (1 : ℝ)) w
      calc |q _ - 1| * |inner ℝ _ w| * ‖w‖ ≤ (1 / 2) * ‖w‖ * ‖w‖ :=
            mul_le_mul_of_nonneg_right (mul_le_mul h1 h2 (abs_nonneg _) (by norm_num)) (norm_nonneg w)
        _ = (1 / 2) * ‖w‖ ^ 2 := by ring
  -- Bound `‖ouGDeriv q θ x‖ ≤ C_G` and `‖ouGDeriv q θ x₁ - ouGDeriv q θ x₂‖ ≤ L_G ‖x₁ - x₂‖`:
  let C_G : ℝ := (Real.sin ε)⁻¹ * (d : ℝ) * ((d : ℝ) + 1)
  let L_G : ℝ := (Real.sin ε)⁻¹ * (d : ℝ) * K * ((d : ℝ) + 1)
  have hDG_bd : ∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x, ‖ouGDeriv q θ x‖ ≤ C_G := fun θ hθ x => by
    unfold ouGDeriv
    rw [norm_smul, Real.norm_eq_abs]
    have hsum : ‖∑ i : Fin d, ((innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
          inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
        (ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight
          (EuclideanSpace.single i (1 : ℝ))‖ ≤ (d : ℝ) * ((d : ℝ) + 1) := by
      refine le_trans (norm_sum_le _ _) ?_
      calc ∑ i : Fin d, ‖((innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
              inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
            (ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight
              (EuclideanSpace.single i (1 : ℝ))‖
          ≤ ∑ _i : Fin d, ((d : ℝ) + 1) := Finset.sum_le_sum fun i _ => by
            rw [ContinuousLinearMap.norm_smulRight_apply, hnorm_single i, mul_one]
            have h1 : ‖innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
                inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)‖ ≤ (1 / 2) * (d : ℝ) := by
              refine le_trans (hinnerSL_norm _) ?_
              calc ‖∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d‖
                  ≤ ∫ w, ‖((q (Real.cos θ • x + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w‖ ∂stdGauss d :=
                    norm_integral_le_integral_norm _
                _ ≤ ∫ w, (1 / 2 : ℝ) * ‖w‖ ^ 2 ∂stdGauss d := by
                    refine integral_mono (hG_int θ x i).norm (hint_w2.const_mul _) fun w => ?_
                    rw [norm_smul, Real.norm_eq_abs, abs_mul]
                    have hqw := hq.2.1 (Real.cos θ • x + Real.sin θ • w)
                    have hq1 : |q (Real.cos θ • x + Real.sin θ • w) - 1| ≤ 1 / 2 :=
                      abs_le.mpr ⟨by linarith [hqw.1], by linarith [hqw.2]⟩
                    have hin : |inner ℝ (EuclideanSpace.single i (1 : ℝ)) w| ≤ ‖w‖ := by
                      simpa [hnorm_single i] using abs_real_inner_le_norm (EuclideanSpace.single i (1 : ℝ)) w
                    calc _ ≤ (1 / 2) * ‖w‖ * ‖w‖ := mul_le_mul_of_nonneg_right (mul_le_mul hq1 hin (abs_nonneg _) (by norm_num)) (norm_nonneg w)
                      _ = (1 / 2) * ‖w‖ ^ 2 := by ring
                _ = (1 / 2) * (d : ℝ) := by rw [integral_const_mul, stdGauss_integral_norm_sq d]
            have h2 : ‖(ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖ ≤ 1 / 2 := by
              rw [norm_smul, Real.norm_eq_abs]
              have hq1 : |ouQ q θ x - 1| ≤ 1 / 2 :=
                abs_le.mpr ⟨by linarith [(ouQ_bounds hq θ x).1], by linarith [(ouQ_bounds hq θ x).2]⟩
              have hn1 : ‖innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖ ≤ 1 := by
                have h := hinnerSL_norm (EuclideanSpace.single i (1 : ℝ))
                rwa [hnorm_single i] at h
              calc |ouQ q θ x - 1| * ‖innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖ ≤ (1 / 2) * 1 :=
                    mul_le_mul hq1 hn1 (norm_nonneg _) (by norm_num)
                _ = 1 / 2 := mul_one _
            have htri := norm_sub_le (innerSL ℝ (∫ w, ((q (Real.cos θ • x + Real.sin θ • w) - 1) *
              inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d))
              ((ouQ q θ x - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ)))
            linarith only [htri, h1, h2, Nat.cast_nonneg (α := ℝ) d]
        _ = (d : ℝ) * ((d : ℝ) + 1) := by simp; ring
    calc |Real.cos θ / Real.sin θ| * _ ≤ (Real.sin ε)⁻¹ * ((d : ℝ) * ((d : ℝ) + 1)) :=
          mul_le_mul (hα_bd θ hθ) hsum (norm_nonneg _) (by positivity)
      _ = C_G := by dsimp [C_G]; ring
  have hDG_lip : ∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x₁ x₂, ‖ouGDeriv q θ x₁ - ouGDeriv q θ x₂‖ ≤ L_G * ‖x₁ - x₂‖ :=
    fun θ hθ x₁ x₂ => by
      unfold ouGDeriv
      rw [show (Real.cos θ / Real.sin θ) • ∑ i : Fin d, ((innerSL ℝ (∫ w, ((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) *
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
          (ouQ q θ x₁ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ)) -
        (Real.cos θ / Real.sin θ) • ∑ i : Fin d, ((innerSL ℝ (∫ w, ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) *
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
          (ouQ q θ x₂ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ)) =
        (Real.cos θ / Real.sin θ) • (∑ i : Fin d, ((innerSL ℝ (∫ w, ((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) *
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
          (ouQ q θ x₁ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ)) -
        ∑ i : Fin d, ((innerSL ℝ (∫ w, ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) *
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
          (ouQ q θ x₂ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ))) by
        rw [smul_sub], norm_smul, Real.norm_eq_abs, ← Finset.sum_sub_distrib]
      have hsum : ‖∑ i : Fin d,
          (((innerSL ℝ (∫ w, ((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
              (ouQ q θ x₁ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ)) -
           ((innerSL ℝ (∫ w, ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d)) -
              (ouQ q θ x₂ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).smulRight (EuclideanSpace.single i (1 : ℝ)))‖ ≤
          (d : ℝ) * (K * ((d : ℝ) + 1) * ‖x₁ - x₂‖) := by
        refine le_trans (norm_sum_le _ _) ?_
        calc ∑ i : Fin d, ‖_‖ ≤ ∑ _i : Fin d, (K * ((d : ℝ) + 1) * ‖x₁ - x₂‖) := Finset.sum_le_sum fun i _ => by
              have hsr : ∀ (L₁ L₂ : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ) (v : EuclideanSpace ℝ (Fin d)),
                  L₁.smulRight v - L₂.smulRight v = (L₁ - L₂).smulRight v := fun L₁ L₂ v => by
                ext w; simp [ContinuousLinearMap.smulRight_apply, sub_apply, sub_smul]
              rw [hsr, ContinuousLinearMap.norm_smulRight_apply, hnorm_single i, mul_one]
              set v₁ := ∫ w, ((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d
              set v₂ := ∫ w, ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w ∂stdGauss d
              have hsp : (innerSL ℝ v₁ - (ouQ q θ x₁ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))) -
                  (innerSL ℝ v₂ - (ouQ q θ x₂ - 1) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))) =
                  innerSL ℝ (v₁ - v₂) - (ouQ q θ x₁ - ouQ q θ x₂) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ)) := by
                ext w; simp only [sub_apply, smul_apply, innerSL_apply_apply, inner_sub_left, smul_eq_mul]; ring
              rw [hsp]
              have hv_diff : ‖v₁ - v₂‖ ≤ K * (d : ℝ) * ‖x₁ - x₂‖ := by
                dsimp [v₁, v₂]
                rw [← integral_sub (hG_int θ x₁ i) (hG_int θ x₂ i)]
                calc ‖∫ w, (((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w -
                        ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w) ∂stdGauss d‖
                    ≤ ∫ w, ‖(((q (Real.cos θ • x₁ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w -
                        ((q (Real.cos θ • x₂ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w) • w)‖ ∂stdGauss d :=
                      norm_integral_le_integral_norm _
                  _ ≤ ∫ w, (K * ‖x₁ - x₂‖) * ‖w‖ ^ 2 ∂stdGauss d := by
                      refine integral_mono ((hG_int θ x₁ i).sub (hG_int θ x₂ i)).norm (hint_w2.const_mul _) fun w => ?_
                      dsimp only [Pi.sub_apply]
                      rw [← sub_smul, norm_smul, Real.norm_eq_abs]
                      have hfac : (q (Real.cos θ • x₁ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w -
                          (q (Real.cos θ • x₂ + Real.sin θ • w) - 1) * inner ℝ (EuclideanSpace.single i (1 : ℝ)) w =
                          (q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)) *
                            inner ℝ (EuclideanSpace.single i (1 : ℝ)) w := by ring
                      rw [hfac, abs_mul]
                      have hq_d : |q (Real.cos θ • x₁ + Real.sin θ • w) - q (Real.cos θ • x₂ + Real.sin θ • w)| ≤
                          K * ‖x₁ - x₂‖ := by
                        have hd' : (Real.cos θ • x₁ + Real.sin θ • w) - (Real.cos θ • x₂ + Real.sin θ • w) =
                            Real.cos θ • (x₁ - x₂) := by module
                        calc _ ≤ K * ‖Real.cos θ • (x₁ - x₂)‖ := by rw [← hd']; exact hq.2.2.2 _ _
                          _ = K * (|Real.cos θ| * ‖x₁ - x₂‖) := by rw [norm_smul, Real.norm_eq_abs]
                          _ ≤ K * (1 * ‖x₁ - x₂‖) := mul_le_mul_of_nonneg_left
                                (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one θ) (norm_nonneg _)) hq.1
                          _ = K * ‖x₁ - x₂‖ := by ring
                      have hin : |inner ℝ (EuclideanSpace.single i (1 : ℝ)) w| ≤ ‖w‖ := by
                        simpa [hnorm_single i] using abs_real_inner_le_norm (EuclideanSpace.single i (1 : ℝ)) w
                      calc _ ≤ (K * ‖x₁ - x₂‖) * ‖w‖ * ‖w‖ :=
                            mul_le_mul_of_nonneg_right (mul_le_mul hq_d hin (abs_nonneg _) (mul_nonneg hq.1 (norm_nonneg _))) (norm_nonneg w)
                        _ = (K * ‖x₁ - x₂‖) * ‖w‖ ^ 2 := by ring
                  _ = K * (d : ℝ) * ‖x₁ - x₂‖ := by rw [integral_const_mul, stdGauss_integral_norm_sq d]; ring
              have h1 : ‖innerSL ℝ (v₁ - v₂)‖ ≤ K * (d : ℝ) * ‖x₁ - x₂‖ := le_trans (hinnerSL_norm _) hv_diff
              have h2 : ‖(ouQ q θ x₁ - ouQ q θ x₂) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖ ≤ K * ‖x₁ - x₂‖ := by
                rw [norm_smul, Real.norm_eq_abs]
                have hn1 : ‖innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖ ≤ 1 := by
                  have h := hinnerSL_norm (EuclideanSpace.single i (1 : ℝ))
                  rwa [hnorm_single i] at h
                calc |ouQ q θ x₁ - ouQ q θ x₂| * ‖innerSL ℝ (EuclideanSpace.single i (1 : ℝ))‖
                    ≤ (K * ‖x₁ - x₂‖) * 1 := mul_le_mul (ouQ_lip_x hq θ x₁ x₂) hn1 (norm_nonneg _) (by positivity)
                  _ = K * ‖x₁ - x₂‖ := mul_one _
              have htri := norm_sub_le (innerSL ℝ (v₁ - v₂))
                ((ouQ q θ x₁ - ouQ q θ x₂) • innerSL ℝ (EuclideanSpace.single i (1 : ℝ)))
              linarith only [htri, h1, h2, show K * (d : ℝ) * ‖x₁ - x₂‖ + K * ‖x₁ - x₂‖ = K * ((d : ℝ) + 1) * ‖x₁ - x₂‖ by ring]
          _ = (d : ℝ) * (K * ((d : ℝ) + 1) * ‖x₁ - x₂‖) := by simp
      calc |Real.cos θ / Real.sin θ| * _ ≤ (Real.sin ε)⁻¹ * ((d : ℝ) * (K * ((d : ℝ) + 1) * ‖x₁ - x₂‖)) :=
            mul_le_mul (hα_bd θ hθ) hsum (norm_nonneg _) (by positivity)
        _ = L_G * ‖x₁ - x₂‖ := by dsimp [L_G]; ring
  -- Now combine into `M₁` and `M₂` for `ouWDeriv`:
  let M₁ : ℝ := 2 * C_G + (Real.sin ε)⁻¹
  let M₂ : ℝ := 2 * L_G + 4 * K * C_G + 16 * K * (Real.sin ε)⁻¹
  refine ⟨M₁, M₂, by dsimp [M₁, C_G]; positivity, by dsimp [M₂, L_G, C_G]; positivity, ?_, ?_⟩
  · intro θ hθ x
    unfold ouWDeriv
    have hQ1 : (1 / 2 : ℝ) ≤ ouQ q θ x := (ouQ_bounds hq θ x).1
    have hQ_pos : 0 < ouQ q θ x := by linarith
    have hinv : (ouQ q θ x)⁻¹ ≤ 2 := by rw [inv_le_comm₀ hQ_pos (by norm_num)]; linarith
    have hinv2 : ((ouQ q θ x) ^ 2)⁻¹ ≤ 4 := by
      rw [inv_le_comm₀ (sq_pos_of_pos hQ_pos) (by norm_num)]; nlinarith
    have hA : ‖-(ouQ q θ x)⁻¹ • ouGDeriv q θ x‖ ≤ 2 * C_G := by
      rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv, abs_of_pos hQ_pos]
      exact mul_le_mul hinv (hDG_bd θ hθ x) (norm_nonneg _) (by norm_num)
    have hB : ‖((ouQ q θ x) ^ 2)⁻¹ • ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x)).smulRight (ouG q θ x)‖ ≤
        (Real.sin ε)⁻¹ := by
      rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos (sq_pos_of_pos hQ_pos),
        ContinuousLinearMap.norm_smulRight_apply, norm_smul, Real.norm_eq_abs]
      have hG := ouG_norm_le hq θ x
      have hGi := le_trans (hinnerSL_norm (ouG q θ x)) hG
      have hprod : |Real.cos θ / Real.sin θ| * ‖innerSL ℝ (ouG q θ x)‖ * ‖ouG q θ x‖ ≤ (Real.sin ε)⁻¹ * (1 / 4) := by
        calc _ ≤ (Real.sin ε)⁻¹ * (1 / 2) * (1 / 2) :=
              mul_le_mul (mul_le_mul (hα_bd θ hθ) hGi (norm_nonneg _) (by positivity)) hG (norm_nonneg _) (by positivity)
          _ = (Real.sin ε)⁻¹ * (1 / 4) := by ring
      calc _ ≤ 4 * ((Real.sin ε)⁻¹ * (1 / 4)) := mul_le_mul hinv2 hprod (by positivity) (by norm_num)
        _ = (Real.sin ε)⁻¹ := by ring
    exact le_trans (norm_add_le _ _) (by dsimp [M₁]; linarith only [hA, hB])
  · intro θ hθ x₁ x₂
    unfold ouWDeriv
    have hQ1 : (1 / 2 : ℝ) ≤ ouQ q θ x₁ := (ouQ_bounds hq θ x₁).1
    have hQ2 : (1 / 2 : ℝ) ≤ ouQ q θ x₂ := (ouQ_bounds hq θ x₂).1
    have hQ1_pos : 0 < ouQ q θ x₁ := by linarith
    have hQ2_pos : 0 < ouQ q θ x₂ := by linarith
    have hinv1 : (ouQ q θ x₁)⁻¹ ≤ 2 := by rw [inv_le_comm₀ hQ1_pos (by norm_num)]; linarith
    have hinv2_1 : ((ouQ q θ x₁) ^ 2)⁻¹ ≤ 4 := by rw [inv_le_comm₀ (sq_pos_of_pos hQ1_pos) (by norm_num)]; nlinarith
    have hinv_diff : |(ouQ q θ x₁)⁻¹ - (ouQ q θ x₂)⁻¹| ≤ 4 * K * ‖x₁ - x₂‖ := by
      have heq : (ouQ q θ x₁)⁻¹ - (ouQ q θ x₂)⁻¹ = (ouQ q θ x₂ - ouQ q θ x₁) / (ouQ q θ x₁ * ouQ q θ x₂) := by
        field_simp [hQ1_pos.ne', hQ2_pos.ne']
      rw [heq, abs_div, abs_of_pos (mul_pos hQ1_pos hQ2_pos), abs_sub_comm]
      have hden : (1 / 4 : ℝ) ≤ ouQ q θ x₁ * ouQ q θ x₂ := by nlinarith
      calc _ ≤ (K * ‖x₁ - x₂‖) / (1 / 4) := div_le_div₀ (mul_nonneg hq.1 (norm_nonneg _)) (ouQ_lip_x hq θ x₁ x₂) (by norm_num) hden
        _ = 4 * K * ‖x₁ - x₂‖ := by ring
    have hinv2_diff : |((ouQ q θ x₁) ^ 2)⁻¹ - ((ouQ q θ x₂) ^ 2)⁻¹| ≤ 48 * K * ‖x₁ - x₂‖ := by
      have heq : ((ouQ q θ x₁) ^ 2)⁻¹ - ((ouQ q θ x₂) ^ 2)⁻¹ =
          (ouQ q θ x₂ - ouQ q θ x₁) * (ouQ q θ x₁ + ouQ q θ x₂) / ((ouQ q θ x₁) ^ 2 * (ouQ q θ x₂) ^ 2) := by
        field_simp [hQ1_pos.ne', hQ2_pos.ne']; ring
      rw [heq, abs_div, abs_mul, abs_of_pos (show 0 < ouQ q θ x₁ + ouQ q θ x₂ by linarith),
        abs_of_pos (show 0 < ouQ q θ x₁ ^ 2 * ouQ q θ x₂ ^ 2 by positivity), abs_sub_comm]
      have hden : (1 / 16 : ℝ) ≤ (ouQ q θ x₁) ^ 2 * (ouQ q θ x₂) ^ 2 := by
        have h1 : (1 / 4 : ℝ) ≤ (ouQ q θ x₁) ^ 2 := by nlinarith
        have h2 : (1 / 4 : ℝ) ≤ (ouQ q θ x₂) ^ 2 := by nlinarith
        nlinarith
      have hsum3 : ouQ q θ x₁ + ouQ q θ x₂ ≤ 3 := by linarith [(ouQ_bounds hq θ x₁).2, (ouQ_bounds hq θ x₂).2]
      calc _ ≤ ((K * ‖x₁ - x₂‖) * 3) / (1 / 16) :=
            div_le_div₀ (by positivity) (mul_le_mul (ouQ_lip_x hq θ x₁ x₂) hsum3 (by linarith) (mul_nonneg hq.1 (norm_nonneg _)))
              (by norm_num) hden
        _ = 48 * K * ‖x₁ - x₂‖ := by ring
    -- Split first part `-Q₁⁻¹ DG₁ - (-Q₂⁻¹ DG₂)`:
    have hpart1 : ‖-(ouQ q θ x₁)⁻¹ • ouGDeriv q θ x₁ - -(ouQ q θ x₂)⁻¹ • ouGDeriv q θ x₂‖ ≤
        (2 * L_G + 4 * K * C_G) * ‖x₁ - x₂‖ := by
      have hsp : -(ouQ q θ x₁)⁻¹ • ouGDeriv q θ x₁ - -(ouQ q θ x₂)⁻¹ • ouGDeriv q θ x₂ =
          -(ouQ q θ x₁)⁻¹ • (ouGDeriv q θ x₁ - ouGDeriv q θ x₂) -
            ((ouQ q θ x₁)⁻¹ - (ouQ q θ x₂)⁻¹) • ouGDeriv q θ x₂ := by module
      rw [hsp]
      have hA : ‖-(ouQ q θ x₁)⁻¹ • (ouGDeriv q θ x₁ - ouGDeriv q θ x₂)‖ ≤ 2 * L_G * ‖x₁ - x₂‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv, abs_of_pos hQ1_pos]
        calc _ ≤ 2 * (L_G * ‖x₁ - x₂‖) := mul_le_mul hinv1 (hDG_lip θ hθ x₁ x₂) (norm_nonneg _) (by norm_num)
          _ = 2 * L_G * ‖x₁ - x₂‖ := by ring
      have hB : ‖((ouQ q θ x₁)⁻¹ - (ouQ q θ x₂)⁻¹) • ouGDeriv q θ x₂‖ ≤ 4 * K * C_G * ‖x₁ - x₂‖ := by
        rw [norm_smul, Real.norm_eq_abs]
        calc _ ≤ (4 * K * ‖x₁ - x₂‖) * C_G :=
              mul_le_mul hinv_diff (hDG_bd θ hθ x₂) (norm_nonneg _) (by positivity)
          _ = 4 * K * C_G * ‖x₁ - x₂‖ := by ring
      exact le_trans (norm_sub_le _ _) (by linarith only [hA, hB])
    -- Split second part `Q₁⁻² R₁ - Q₂⁻² R₂` where `R x = (α • innerSL (G x)).smulRight (G x)`:
    let R : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d)) :=
      fun x => ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x)).smulRight (ouG q θ x)
    have hR_bd : ∀ x, ‖R x‖ ≤ (1 / 4) * (Real.sin ε)⁻¹ := fun x => by
      dsimp [R]
      rw [ContinuousLinearMap.norm_smulRight_apply, norm_smul, Real.norm_eq_abs]
      have hG := ouG_norm_le hq θ x
      have hGi := le_trans (hinnerSL_norm (ouG q θ x)) hG
      calc _ ≤ (Real.sin ε)⁻¹ * (1 / 2) * (1 / 2) :=
            mul_le_mul (mul_le_mul (hα_bd θ hθ) hGi (norm_nonneg _) (by positivity)) hG (norm_nonneg _) (by positivity)
        _ = (1 / 4) * (Real.sin ε)⁻¹ := by ring
    have hR_lip : ‖R x₁ - R x₂‖ ≤ K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
      have hsp : R x₁ - R x₂ =
          ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x₁ - ouG q θ x₂)).smulRight (ouG q θ x₁) +
          ((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x₂)).smulRight (ouG q θ x₁ - ouG q θ x₂) := by
        ext v i; dsimp [R]
        simp only [sub_apply, add_apply, ContinuousLinearMap.smulRight_apply, smul_apply,
          innerSL_apply_apply, inner_sub_left, smul_eq_mul, PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply]
        ring
      rw [hsp]
      have hA : ‖((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x₁ - ouG q θ x₂)).smulRight (ouG q θ x₁)‖ ≤
          (1 / 2) * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
        rw [ContinuousLinearMap.norm_smulRight_apply, norm_smul, Real.norm_eq_abs]
        have hGd := le_trans (hinnerSL_norm (ouG q θ x₁ - ouG q θ x₂)) (ouG_lip_x hq θ x₁ x₂)
        calc _ ≤ (Real.sin ε)⁻¹ * (K * ‖x₁ - x₂‖) * (1 / 2) :=
              mul_le_mul (mul_le_mul (hα_bd θ hθ) hGd (norm_nonneg _) (by positivity))
                (ouG_norm_le hq θ x₁) (norm_nonneg _) (by positivity)
          _ = (1 / 2) * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by ring
      have hB : ‖((Real.cos θ / Real.sin θ) • innerSL ℝ (ouG q θ x₂)).smulRight (ouG q θ x₁ - ouG q θ x₂)‖ ≤
          (1 / 2) * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
        rw [ContinuousLinearMap.norm_smulRight_apply, norm_smul, Real.norm_eq_abs]
        have hG2 := le_trans (hinnerSL_norm (ouG q θ x₂)) (ouG_norm_le hq θ x₂)
        calc _ ≤ (Real.sin ε)⁻¹ * (1 / 2) * (K * ‖x₁ - x₂‖) :=
              mul_le_mul (mul_le_mul (hα_bd θ hθ) hG2 (norm_nonneg _) (by positivity))
                (ouG_lip_x hq θ x₁ x₂) (norm_nonneg _) (by positivity)
          _ = (1 / 2) * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by ring
      exact le_trans (norm_add_le _ _) (by linarith only [hA, hB])
    have hpart2 : ‖((ouQ q θ x₁) ^ 2)⁻¹ • R x₁ - ((ouQ q θ x₂) ^ 2)⁻¹ • R x₂‖ ≤
        16 * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
      have hsp : ((ouQ q θ x₁) ^ 2)⁻¹ • R x₁ - ((ouQ q θ x₂) ^ 2)⁻¹ • R x₂ =
          ((ouQ q θ x₁) ^ 2)⁻¹ • (R x₁ - R x₂) + (((ouQ q θ x₁) ^ 2)⁻¹ - ((ouQ q θ x₂) ^ 2)⁻¹) • R x₂ := by module
      rw [hsp]
      have hA : ‖((ouQ q θ x₁) ^ 2)⁻¹ • (R x₁ - R x₂)‖ ≤ 4 * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos (sq_pos_of_pos hQ1_pos)]
        calc _ ≤ 4 * (K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖) := mul_le_mul hinv2_1 hR_lip (norm_nonneg _) (by norm_num)
          _ = 4 * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by ring
      have hB : ‖(((ouQ q θ x₁) ^ 2)⁻¹ - ((ouQ q θ x₂) ^ 2)⁻¹) • R x₂‖ ≤ 12 * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by
        rw [norm_smul, Real.norm_eq_abs]
        calc _ ≤ (48 * K * ‖x₁ - x₂‖) * ((1 / 4) * (Real.sin ε)⁻¹) :=
              mul_le_mul hinv2_diff (hR_bd x₂) (norm_nonneg _) (by positivity)
          _ = 12 * K * (Real.sin ε)⁻¹ * ‖x₁ - x₂‖ := by ring
      exact le_trans (norm_add_le _ _) (by linarith only [hA, hB])
    have htot_sp : (-(ouQ q θ x₁)⁻¹ • ouGDeriv q θ x₁ + ((ouQ q θ x₁) ^ 2)⁻¹ • R x₁) -
        (-(ouQ q θ x₂)⁻¹ • ouGDeriv q θ x₂ + ((ouQ q θ x₂) ^ 2)⁻¹ • R x₂) =
        (-(ouQ q θ x₁)⁻¹ • ouGDeriv q θ x₁ - -(ouQ q θ x₂)⁻¹ • ouGDeriv q θ x₂) +
        (((ouQ q θ x₁) ^ 2)⁻¹ • R x₁ - ((ouQ q θ x₂) ^ 2)⁻¹ • R x₂) := by abel
    change ‖(-(ouQ q θ x₁)⁻¹ • ouGDeriv q θ x₁ + ((ouQ q θ x₁) ^ 2)⁻¹ • R x₁) -
        (-(ouQ q θ x₂)⁻¹ • ouGDeriv q θ x₂ + ((ouQ q θ x₂) ^ 2)⁻¹ • R x₂)‖ ≤ M₂ * ‖x₁ - x₂‖
    rw [htot_sp]
    exact le_trans (norm_add_le _ _) (by dsimp [M₂]; linarith only [hpart1, hpart2])

/-- Backward induction for `C^{1,1}` bounds on `F_k(x) = ψ(eulerLoop q a h m x)` along `[ε, π / 2]`. -/
private lemma backward_euler_C11 {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {ε M₁ M₂ : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ Real.pi / 2) (hM₁ : 0 ≤ M₁) (hM₂ : 0 ≤ M₂)
    (hDW_bd : ∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x, ‖ouWDeriv q θ x‖ ≤ M₁)
    (hDW_lip : ∀ θ ∈ Set.Icc ε (Real.pi / 2), ∀ x₁ x₂, ‖ouWDeriv q θ x₁ - ouWDeriv q θ x₂‖ ≤ M₂ * ‖x₁ - x₂‖)
    {ψ : EuclideanSpace ℝ (Fin d) → ℝ} {Dψ : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)}
    {L₁ L₂ : ℝ} (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hψ_fd : ∀ x, HasFDerivAt ψ (Dψ x) x)
    (hDψ_bd : ∀ x, ‖Dψ x‖ ≤ L₁)
    (hDψ_lip : ∀ x₁ x₂, ‖Dψ x₁ - Dψ x₂‖ ≤ L₂ * ‖x₁ - x₂‖)
    {a h : ℝ} (hh : 0 ≤ h) (m : ℕ) (ha_ge : ε ≤ a) (ha_le : a + (m : ℝ) * h ≤ Real.pi / 2) :
    ∃ DF : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ),
      (∀ x, HasFDerivAt (fun z => ψ (eulerLoop q a h m z)) (DF x) x) ∧
      (∀ x, ‖DF x‖ ≤ L₁ * Real.exp (M₁ * (m : ℝ) * h)) ∧
      (∀ x₁ x₂, ‖DF x₁ - DF x₂‖ ≤
        (L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * (m : ℝ) * h) * ‖x₁ - x₂‖) := by
  induction m generalizing a with
  | zero =>
      refine ⟨Dψ, fun x => hψ_fd x, fun x => by simpa using hDψ_bd x, fun x₁ x₂ => by simpa using hDψ_lip x₁ x₂⟩
  | succ m ih =>
      have ha_mem : a ∈ Set.Icc ε (Real.pi / 2) := ⟨ha_ge, by
        have : 0 ≤ ((m + 1 : ℕ) : ℝ) * h := mul_nonneg (Nat.cast_nonneg _) hh
        linarith⟩
      have hsin : Real.sin a ≠ 0 :=
        (Real.sin_pos_of_pos_of_lt_pi (lt_of_lt_of_le hε0 ha_mem.1) (by linarith [ha_mem.2, Real.pi_pos])).ne'
      have ha_next_le : (a + h) + (m : ℝ) * h ≤ Real.pi / 2 := by push_cast at ha_le; linarith
      obtain ⟨DF', hDF'_fd, hDF'_bd, hDF'_lip⟩ := ih (by linarith) ha_next_le
      let S : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun x => x + h • ouW q a x
      let DS : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d)) :=
        fun x => ContinuousLinearMap.id ℝ _ + h • ouWDeriv q a x
      have hS_fd : ∀ x, HasFDerivAt S (DS x) x := fun x =>
        (hasFDerivAt_id x).add ((hasFDerivAt_ouW hq hsin x).const_smul h)
      have hDS_bd : ∀ x, ‖DS x‖ ≤ Real.exp (M₁ * h) := fun x => by
        dsimp [DS]
        have h1 : ‖ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))‖ ≤ 1 := ContinuousLinearMap.norm_id_le
        have h2 : ‖h • ouWDeriv q a x‖ ≤ M₁ * h := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hh]
          calc h * ‖ouWDeriv q a x‖ ≤ h * M₁ := mul_le_mul_of_nonneg_left (hDW_bd a ha_mem x) hh
            _ = M₁ * h := mul_comm _ _
        have h3 : 1 + M₁ * h ≤ Real.exp (M₁ * h) := by linarith [Real.add_one_le_exp (M₁ * h)]
        linarith only [norm_add_le (ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) (h • ouWDeriv q a x), h1, h2, h3]
      have hS_lip : ∀ x₁ x₂, ‖S x₁ - S x₂‖ ≤ Real.exp (M₁ * h) * ‖x₁ - x₂‖ := fun x₁ x₂ => by
        -- By MVT on `t ↦ ⟨S(x₁ + t(x₂ - x₁)), u⟩`!
        refine norm_le_of_inner_unit _ (by positivity) fun u hu => ?_
        let g : ℝ → ℝ := fun t => inner ℝ (S (x₁ + t • (x₂ - x₁))) u
        have hg_d : ∀ t : ℝ, HasDerivAt g (inner ℝ (DS (x₁ + t • (x₂ - x₁)) (x₂ - x₁)) u) t := fun t => by
          have hline : HasDerivAt (fun r : ℝ => x₁ + r • (x₂ - x₁)) (x₂ - x₁) t := by
            simpa [one_smul] using ((hasDerivAt_id t).smul_const (x₂ - x₁)).const_add x₁
          have hc := ((innerSL ℝ).flip u).hasFDerivAt.comp (x₁ + t • (x₂ - x₁)) (hS_fd (x₁ + t • (x₂ - x₁)))
          exact (hc.comp_hasDerivAt t hline).congr_deriv (by
            simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply, innerSL_apply_apply]; rfl)
        obtain ⟨c, _, hslope⟩ := exists_hasDerivAt_eq_slope g _ zero_lt_one
          (fun t _ => (hg_d t).continuousAt.continuousWithinAt) (fun t _ => hg_d t)
        rw [sub_zero, div_one] at hslope
        have hdiff : g 1 - g 0 = inner ℝ (S x₂ - S x₁) u := by dsimp [g]; simp [inner_sub_left]
        rw [show inner ℝ (S x₁ - S x₂) u = -inner ℝ (S x₂ - S x₁) u by rw [← inner_neg_left, neg_sub],
          abs_neg, ← hdiff, ← hslope]
        calc |inner ℝ (DS (x₁ + c • (x₂ - x₁)) (x₂ - x₁)) u|
            ≤ ‖DS (x₁ + c • (x₂ - x₁)) (x₂ - x₁)‖ * ‖u‖ := abs_real_inner_le_norm _ _
          _ ≤ (‖DS (x₁ + c • (x₂ - x₁))‖ * ‖x₂ - x₁‖) * 1 :=
              mul_le_mul (ContinuousLinearMap.le_opNorm _ _) hu (norm_nonneg u) (by positivity)
          _ ≤ Real.exp (M₁ * h) * ‖x₁ - x₂‖ := by
              rw [mul_one, norm_sub_rev]; exact mul_le_mul_of_nonneg_right (hDS_bd _) (norm_nonneg _)
      have hDS_lip : ∀ x₁ x₂, ‖DS x₁ - DS x₂‖ ≤ M₂ * h * ‖x₁ - x₂‖ := fun x₁ x₂ => by
        dsimp [DS]; rw [add_sub_add_left_eq_sub,
          show h • ouWDeriv q a x₁ - h • ouWDeriv q a x₂ = h • (ouWDeriv q a x₁ - ouWDeriv q a x₂) by rw [smul_sub],
          norm_smul, Real.norm_eq_abs, abs_of_nonneg hh]
        calc h * ‖ouWDeriv q a x₁ - ouWDeriv q a x₂‖ ≤ h * (M₂ * ‖x₁ - x₂‖) :=
              mul_le_mul_of_nonneg_left (hDW_lip a ha_mem x₁ x₂) hh
          _ = M₂ * h * ‖x₁ - x₂‖ := by ring
      refine ⟨fun x => (DF' (S x)).comp (DS x), fun x => ?_, fun x => ?_, fun x₁ x₂ => ?_⟩
      · exact (hDF'_fd (S x)).comp x (hS_fd x)
      · calc ‖(DF' (S x)).comp (DS x)‖ ≤ ‖DF' (S x)‖ * ‖DS x‖ := ContinuousLinearMap.opNorm_comp_le _ _
          _ ≤ (L₁ * Real.exp (M₁ * (m : ℝ) * h)) * Real.exp (M₁ * h) :=
              mul_le_mul (hDF'_bd (S x)) (hDS_bd x) (norm_nonneg _) (by positivity)
          _ = L₁ * Real.exp (M₁ * ((m + 1 : ℕ) : ℝ) * h) := by
              rw [mul_assoc, ← Real.exp_add]; congr 2; push_cast; ring
      · have hsp : (DF' (S x₁)).comp (DS x₁) - (DF' (S x₂)).comp (DS x₂) =
            (DF' (S x₁) - DF' (S x₂)).comp (DS x₁) + (DF' (S x₂)).comp (DS x₁ - DS x₂) := by
          ext v; simp [ContinuousLinearMap.comp_apply, sub_apply]
        rw [hsp]
        have hA : ‖(DF' (S x₁) - DF' (S x₂)).comp (DS x₁)‖ ≤
            (L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ := by
          calc ‖(DF' (S x₁) - DF' (S x₂)).comp (DS x₁)‖
              ≤ ‖DF' (S x₁) - DF' (S x₂)‖ * ‖DS x₁‖ := ContinuousLinearMap.opNorm_comp_le _ _
            _ ≤ ((L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * (m : ℝ) * h) * ‖S x₁ - S x₂‖) * Real.exp (M₁ * h) :=
                mul_le_mul (hDF'_lip (S x₁) (S x₂)) (hDS_bd x₁) (norm_nonneg _) (by positivity)
            _ ≤ ((L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * (m : ℝ) * h) * (Real.exp (M₁ * h) * ‖x₁ - x₂‖)) *
                  Real.exp (M₁ * h) :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hS_lip x₁ x₂) (by positivity)) (Real.exp_pos _).le
            _ = (L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ := by
                have hex : Real.exp (2 * M₁ * (m : ℝ) * h) * Real.exp (M₁ * h) * Real.exp (M₁ * h) =
                    Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) := by
                  rw [← Real.exp_add, ← Real.exp_add]; congr 1; push_cast; ring
                rw [← hex]; ring
        have hB : ‖(DF' (S x₂)).comp (DS x₁ - DS x₂)‖ ≤
            (L₁ * M₂ * h) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ := by
          have hex_mono : Real.exp (M₁ * (m : ℝ) * h) ≤ Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) := by
            refine Real.exp_le_exp.mpr ?_
            have : 0 ≤ M₁ * (m : ℝ) * h := by positivity
            have : 0 ≤ M₁ * h := by positivity
            push_cast; nlinarith
          calc ‖(DF' (S x₂)).comp (DS x₁ - DS x₂)‖
              ≤ ‖DF' (S x₂)‖ * ‖DS x₁ - DS x₂‖ := ContinuousLinearMap.opNorm_comp_le _ _
            _ ≤ (L₁ * Real.exp (M₁ * (m : ℝ) * h)) * (M₂ * h * ‖x₁ - x₂‖) :=
                mul_le_mul (hDF'_bd (S x₂)) (hDS_lip x₁ x₂) (norm_nonneg _) (by positivity)
            _ ≤ (L₁ * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h)) * (M₂ * h * ‖x₁ - x₂‖) :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hex_mono hL₁) (by positivity)
            _ = (L₁ * M₂ * h) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ := by ring
        have hsum := le_trans (norm_add_le _ _) (add_le_add hA hB)
        have heq : (L₂ + L₁ * M₂ * ((m : ℝ) * h)) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ +
            (L₁ * M₂ * h) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ =
            (L₂ + L₁ * M₂ * (((m + 1 : ℕ) : ℝ) * h)) * Real.exp (2 * M₁ * ((m + 1 : ℕ) : ℝ) * h) * ‖x₁ - x₂‖ := by
          push_cast; ring
        linarith only [hsum, heq]

/-- One-step Euler pairing error for a bounded `C^{1,1}` test `F`:
`|∫ F(x) ouQ(θ + h, x) dγ - ∫ F(x + h • ouW(θ, x)) ouQ(θ, x) dγ| ≤ C * h²`! -/
private lemma one_step_euler_pairing_err {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {F : EuclideanSpace ℝ (Fin d) → ℝ} {DF : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)}
    {M₀ L₁ L₂ : ℝ} (hM₀ : 0 ≤ M₀) (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hfd : ∀ x, HasFDerivAt F (DF x) x) (hF_bd : ∀ x, |F x| ≤ M₀)
    (hDF_bd : ∀ x, ‖DF x‖ ≤ L₁) (hDF_lip : ∀ x₁ x₂, ‖DF x₁ - DF x₂‖ ≤ L₂ * ‖x₁ - x₂‖)
    {θ h : ℝ} (hh : 0 ≤ h) :
    |(∫ x, F x * ouQ q (θ + h) x ∂stdGauss d) -
        (∫ x, F (x + h • ouW q θ x) * ouQ q θ x ∂stdGauss d)| ≤
      (2 * L₁ * K * (Real.sqrt d + 1) + (3 / 2) * L₂) * h ^ 2 := by
  have hK := hq.1
  have hDF_cont : Continuous DF := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (L₂ + 1), by positivity, fun y hy => ?_⟩
    rw [dist_eq_norm] at hy ⊢
    calc ‖DF y - DF x‖ ≤ L₂ * ‖y - x‖ := hDF_lip y x
      _ ≤ (L₂ + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
      _ < (L₂ + 1) * (ε / (L₂ + 1)) := mul_lt_mul_of_pos_left hy (by linarith)
      _ = ε := mul_div_cancel₀ ε (by linarith)
  have hF_cont : Continuous F := continuous_iff_continuousAt.mpr fun x => (hfd x).continuousAt
  have hQ_cont : ∀ s, Continuous (ouQ q s) := fun s => by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hy
    calc |ouQ q s y - ouQ q s x| ≤ K * ‖y - x‖ := ouQ_lip_x hq s y x
      _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
      _ < (K + 1) * (ε / (K + 1)) := mul_lt_mul_of_pos_left hy (by linarith)
      _ = ε := mul_div_cancel₀ ε (by linarith)
  have hW_cont : Continuous (ouW q θ) := by
    rw [Metric.continuous_iff]; intro x ε hε
    refine ⟨ε / (4 * K + 1), by positivity, fun y hy => ?_⟩
    rw [dist_eq_norm] at hy ⊢
    calc ‖ouW q θ y - ouW q θ x‖ ≤ 4 * K * ‖y - x‖ := ouW_lip_x hq θ y x
      _ ≤ (4 * K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
      _ < (4 * K + 1) * (ε / (4 * K + 1)) := mul_lt_mul_of_pos_left hy (by linarith)
      _ = ε := mul_div_cancel₀ ε (by linarith)
  have hint_FQ : ∀ s, Integrable (fun x => F x * ouQ q s x) (stdGauss d) := fun s =>
    Integrable.mono' (integrable_const (M₀ * (3 / 2))) (hF_cont.mul (hQ_cont s)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ ouQ q s x by linarith [(ouQ_bounds hq s x).1])]
        exact mul_le_mul (hF_bd x) (ouQ_bounds hq s x).2 (by linarith [(ouQ_bounds hq s x).1]) hM₀)
  have hint_Fstep : Integrable (fun x => F (x + h • ouW q θ x) * ouQ q θ x) (stdGauss d) :=
    Integrable.mono' (integrable_const (M₀ * (3 / 2)))
      ((hF_cont.comp (continuous_id.add (continuous_const_smul h |>.comp hW_cont))).mul (hQ_cont θ)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ ouQ q θ x by linarith [(ouQ_bounds hq θ x).1])]
        exact mul_le_mul (hF_bd _) (ouQ_bounds hq θ x).2 (by linarith [(ouQ_bounds hq θ x).1]) hM₀)
  have hint_DFG : ∀ s, Integrable (fun x => -(DF x (ouG q s x))) (stdGauss d) := fun s => by
    have hG_cont : Continuous (ouG q s) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / (K + 1), by positivity, fun y hy => ?_⟩
      rw [dist_eq_norm] at hy ⊢
      calc ‖ouG q s y - ouG q s x‖ ≤ K * ‖y - x‖ := ouG_lip_x hq s y x
        _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
        _ < (K + 1) * (ε / (K + 1)) := mul_lt_mul_of_pos_left hy (by linarith [hq.1])
        _ = ε := mul_div_cancel₀ ε (by linarith [hq.1])
    refine Integrable.mono' (integrable_const (L₁ * (1 / 2)))
      (isBoundedBilinearMap_apply.continuous.comp (hDF_cont.prodMk hG_cont)).neg.aestronglyMeasurable ?_
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_neg]
    exact le_trans (ContinuousLinearMap.le_opNorm (DF x) (ouG q s x))
      (mul_le_mul (hDF_bd x) (ouG_norm_le hq s x) (norm_nonneg _) hL₁)
  -- Split into Term A (continuity equation via MVT on `[θ, θ + h]`) and Term B (Taylor of `F`)!
  rcases eq_or_lt_of_le hh with rfl | hh_pos
  · simp
  · -- Term A: MVT on `s ↦ ∫ F(x) ouQ(s, x) dγ` gives `c ∈ (θ, θ + h)`!
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => ∫ x, F x * ouQ q s x ∂stdGauss d)
      (fun s => ∫ x, -(DF x (ouG q s x)) ∂stdGauss d) (by linarith : θ < θ + h)
      (fun s _ => (hasDerivAt_ouQ_pairing hq hfd hDF_cont hM₀ hL₁ hF_bd hDF_bd s).continuousAt.continuousWithinAt)
      (fun s _ => hasDerivAt_ouQ_pairing hq hfd hDF_cont hM₀ hL₁ hF_bd hDF_bd s)
    have hA_eq : (∫ x, F x * ouQ q (θ + h) x ∂stdGauss d) - (∫ x, F x * ouQ q θ x ∂stdGauss d) =
        h * ∫ x, -(DF x (ouG q c x)) ∂stdGauss d := by
      rw [add_sub_cancel_left] at hslope
      field_simp [hh_pos.ne'] at hslope; linarith
    have hA_diff : |(∫ x, -(DF x (ouG q c x)) ∂stdGauss d) - (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)| ≤
        2 * L₁ * K * (Real.sqrt d + 1) * h := by
      rw [← integral_sub (hint_DFG c) (hint_DFG θ)]
      have hint_norm : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
        (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
      calc |∫ x, (-(DF x (ouG q c x)) - -(DF x (ouG q θ x))) ∂stdGauss d|
          ≤ ∫ x, |-(DF x (ouG q c x)) - -(DF x (ouG q θ x))| ∂stdGauss d := abs_integral_le_integral_abs
        _ ≤ ∫ x, (L₁ * K * h) * (‖x‖ + Real.sqrt d) ∂stdGauss d := by
            refine integral_mono ((hint_DFG c).sub (hint_DFG θ)).abs
              ((hint_norm.add (integrable_const _)).const_mul _) fun x => ?_
            have heq : -(DF x (ouG q c x)) - -(DF x (ouG q θ x)) = -(DF x (ouG q c x - ouG q θ x)) := by
              rw [map_sub]; ring
            rw [heq, abs_neg]
            have hct : |c - θ| ≤ h := by rw [abs_of_pos (by linarith [hc.1])]; linarith [hc.2]
            calc |DF x (ouG q c x - ouG q θ x)| ≤ ‖DF x‖ * ‖ouG q c x - ouG q θ x‖ := by
                  simpa only [Real.norm_eq_abs] using ContinuousLinearMap.le_opNorm (DF x) (ouG q c x - ouG q θ x)
              _ ≤ L₁ * (K * (‖x‖ + Real.sqrt d) * |c - θ|) :=
                  mul_le_mul (hDF_bd x) (ouG_lip_theta hq c θ x) (norm_nonneg _) hL₁
              _ ≤ L₁ * (K * (‖x‖ + Real.sqrt d) * h) :=
                  mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hct (by positivity)) hL₁
              _ = (L₁ * K * h) * (‖x‖ + Real.sqrt d) := by ring
        _ = (L₁ * K * h) * ((∫ x, ‖x‖ ∂stdGauss d) + Real.sqrt d) := by
            rw [integral_const_mul, integral_add hint_norm (integrable_const _)]; simp
        _ ≤ (L₁ * K * h) * (Real.sqrt d + Real.sqrt d) :=
            mul_le_mul_of_nonneg_left (by linarith [stdGauss_integral_norm_le d]) (by positivity)
        _ ≤ 2 * L₁ * K * (Real.sqrt d + 1) * h := by
            have hnn : 0 ≤ L₁ * K * h := by positivity
            nlinarith only [hnn, Real.sqrt_nonneg d]
    -- Term B: Pointwise 1st-order Taylor expansion of `F(x + h W) - F(x)`!
    -- Notice: `(DF x (h • ouW q θ x)) * ouQ q θ x = h * (-(DF x (ouG q θ x)))` (exact cancellation!)!
    have hB_pt : ∀ x, |(F (x + h • ouW q θ x) - F x) * ouQ q θ x - h * (-(DF x (ouG q θ x)))| ≤
        (3 / 2) * L₂ * h ^ 2 := fun x => by
      let v := h • ouW q θ x
      let g : ℝ → ℝ := fun t => F (x + t • v)
      have hg_d : ∀ t : ℝ, HasDerivAt g (DF (x + t • v) v) t := fun t => by
        have hline : HasDerivAt (fun r : ℝ => x + r • v) v t := by
          simpa [one_smul] using ((hasDerivAt_id t).smul_const v).const_add x
        exact (hfd (x + t • v)).comp_hasDerivAt t hline
      obtain ⟨t, ht, hst⟩ := exists_hasDerivAt_eq_slope g _ zero_lt_one
        (fun t _ => (hg_d t).continuousAt.continuousWithinAt) (fun t _ => hg_d t)
      rw [sub_zero, div_one] at hst
      have hdiff : F (x + v) - F x = DF (x + t • v) v := by
        have h0 : g 0 = F x := by simp [g]
        have h1 : g 1 = F (x + v) := by simp [g]
        linarith
      have hcancel : DF x v * ouQ q θ x = h * (-(DF x (ouG q θ x))) := by
        have hQ_pos : 0 < ouQ q θ x := by linarith [(ouQ_bounds hq θ x).1]
        dsimp [v, ouW]
        rw [map_smul, map_smul, smul_eq_mul, smul_eq_mul]
        field_simp [hQ_pos.ne']
      have hrem : |F (x + v) - F x - DF x v| ≤ L₂ * h ^ 2 := by
        rw [hdiff, show DF (x + t • v) v - DF x v = (DF (x + t • v) - DF x) v by simp]
        have hv_le : ‖v‖ ≤ h := by
          dsimp [v]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos hh_pos]
          exact mul_le_of_le_one_right hh_pos.le (ouW_norm_le hq θ x)
        have htv_le : ‖(x + t • v) - x‖ ≤ h := by
          rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos ht.1]
          exact le_trans (mul_le_of_le_one_left (norm_nonneg v) ht.2.le) hv_le
        calc |(DF (x + t • v) - DF x) v| ≤ ‖DF (x + t • v) - DF x‖ * ‖v‖ := by
              simpa only [Real.norm_eq_abs] using ContinuousLinearMap.le_opNorm (DF (x + t • v) - DF x) v
          _ ≤ (L₂ * ‖(x + t • v) - x‖) * ‖v‖ := mul_le_mul_of_nonneg_right (hDF_lip _ _) (norm_nonneg v)
          _ ≤ (L₂ * h) * h := mul_le_mul (mul_le_mul_of_nonneg_left htv_le hL₂) hv_le (norm_nonneg v) (by positivity)
          _ = L₂ * h ^ 2 := by ring
      have heq_B : (F (x + v) - F x) * ouQ q θ x - h * (-(DF x (ouG q θ x))) =
          (F (x + v) - F x - DF x v) * ouQ q θ x := by rw [← hcancel]; ring
      change |(F (x + v) - F x) * ouQ q θ x - h * (-(DF x (ouG q θ x)))| ≤ (3 / 2) * L₂ * h ^ 2
      rw [heq_B, abs_mul, abs_of_pos (show 0 < ouQ q θ x by linarith [(ouQ_bounds hq θ x).1])]
      calc |F (x + v) - F x - DF x v| * ouQ q θ x ≤ (L₂ * h ^ 2) * (3 / 2) :=
            mul_le_mul hrem (ouQ_bounds hq θ x).2 (by linarith [(ouQ_bounds hq θ x).1]) (by positivity)
        _ = (3 / 2) * L₂ * h ^ 2 := by ring
    have hB_int : |(∫ x, F (x + h • ouW q θ x) * ouQ q θ x ∂stdGauss d) -
        (∫ x, F x * ouQ q θ x ∂stdGauss d) - h * (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)| ≤
        (3 / 2) * L₂ * h ^ 2 := by
      have hint_diff : Integrable (fun x => F (x + h • ouW q θ x) * ouQ q θ x - F x * ouQ q θ x) (stdGauss d) :=
        hint_Fstep.sub (hint_FQ θ)
      rw [← integral_sub hint_Fstep (hint_FQ θ), ← integral_const_mul,
        ← integral_sub hint_diff ((hint_DFG θ).const_mul h)]
      calc |∫ x, (F (x + h • ouW q θ x) * ouQ q θ x - F x * ouQ q θ x - h * -(DF x (ouG q θ x))) ∂stdGauss d|
          ≤ ∫ x, |F (x + h • ouW q θ x) * ouQ q θ x - F x * ouQ q θ x - h * -(DF x (ouG q θ x))| ∂stdGauss d :=
            abs_integral_le_integral_abs
        _ ≤ ∫ _x, (3 / 2) * L₂ * h ^ 2 ∂stdGauss d := by
            refine integral_mono (hint_diff.sub ((hint_DFG θ).const_mul h)).abs
              (integrable_const _) fun x => by
                have := hB_pt x; rwa [sub_mul] at this
        _ = (3 / 2) * L₂ * h ^ 2 := by simp
    -- Combine Term A and Term B!
    have hcomb : (∫ x, F x * ouQ q (θ + h) x ∂stdGauss d) - (∫ x, F (x + h • ouW q θ x) * ouQ q θ x ∂stdGauss d) =
        h * ((∫ x, -(DF x (ouG q c x)) ∂stdGauss d) - (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)) -
        ((∫ x, F (x + h • ouW q θ x) * ouQ q θ x ∂stdGauss d) - (∫ x, F x * ouQ q θ x ∂stdGauss d) -
          h * (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)) := by linarith only [hA_eq]
    rw [hcomb]
    have htri := abs_sub (h * ((∫ x, -(DF x (ouG q c x)) ∂stdGauss d) - (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)))
      ((∫ x, F (x + h • ouW q θ x) * ouQ q θ x ∂stdGauss d) - (∫ x, F x * ouQ q θ x ∂stdGauss d) -
        h * (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d))
    rw [abs_mul, abs_of_pos hh_pos] at htri
    have h1 : h * |(∫ x, -(DF x (ouG q c x)) ∂stdGauss d) - (∫ x, -(DF x (ouG q θ x)) ∂stdGauss d)| ≤
        2 * L₁ * K * (Real.sqrt d + 1) * h ^ 2 := by
      calc _ ≤ h * (2 * L₁ * K * (Real.sqrt d + 1) * h) := mul_le_mul_of_nonneg_left hA_diff hh_pos.le
        _ = 2 * L₁ * K * (Real.sqrt d + 1) * h ^ 2 := by ring
    linarith only [htri, h1, hB_int]

/-- Exact pairing identity for `ouTransportMap q` against ANY bounded `C^{1,1}` test `ψ`! -/
theorem integral_ouTransportMap_C11 {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {ψ : EuclideanSpace ℝ (Fin d) → ℝ} {Dψ : EuclideanSpace ℝ (Fin d) → (EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)}
    {M₀ L₁ L₂ : ℝ} (hM₀ : 0 ≤ M₀) (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hψ_fd : ∀ x, HasFDerivAt ψ (Dψ x) x) (hψ_bd : ∀ x, |ψ x| ≤ M₀)
    (hDψ_bd : ∀ x, ‖Dψ x‖ ≤ L₁) (hDψ_lip : ∀ x₁ x₂, ‖Dψ x₁ - Dψ x₂‖ ≤ L₂ * ‖x₁ - x₂‖) :
    ∫ x, ψ (ouTransportMap q x) * q x ∂stdGauss d = ∫ x, ψ x ∂stdGauss d := by
  have hK := hq.1
  have hψ_cont : Continuous ψ := continuous_iff_continuousAt.mpr fun x => (hψ_fd x).continuousAt
  -- Step 1: For EVERY `ε ∈ (0, π / 2)`, `∫ ψ(ouFlowFrom q ε x) * ouQ q ε x dγ = ∫ ψ x dγ`!
  have hstep_eps : ∀ ε : ℝ, 0 < ε → ε < Real.pi / 2 →
      ∫ x, ψ (ouFlowFrom q ε x) * ouQ q ε x ∂stdGauss d = ∫ x, ψ x ∂stdGauss d := fun ε hε0 hε1 => by
    obtain ⟨M₁, M₂, hM₁, hM₂, hDW_bd, hDW_lip⟩ := ouWDeriv_bounds hq hε0 hε1.le
    -- Telescoping bound at resolution `N = 2^n`:
    let B₁ : ℝ := L₁ * Real.exp (M₁ * (Real.pi / 2))
    let B₂ : ℝ := (L₂ + L₁ * M₂ * (Real.pi / 2)) * Real.exp (2 * M₁ * (Real.pi / 2))
    let C_err : ℝ := (2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * (Real.pi / 2) ^ 2
    have htele : ∀ n : ℕ,
        |(∫ x, ψ x ∂stdGauss d) - (∫ x, ψ (eulerFlow q ε (Real.pi / 2) (2 ^ n) x) * ouQ q ε x ∂stdGauss d)| ≤
          C_err / ((2 ^ n : ℕ) : ℝ) := fun n => by
      set N : ℕ := 2 ^ n
      have hN0 : N ≠ 0 := pow_ne_zero n (by norm_num)
      have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hN0)
      set h : ℝ := (Real.pi / 2 - ε) / (N : ℝ)
      have hh : 0 ≤ h := div_nonneg (by linarith) hNpos.le
      have hNh : (N : ℝ) * h = Real.pi / 2 - ε := mul_div_cancel₀ _ hNpos.ne'
      let G_seq : ℕ → ℝ := fun k =>
        ∫ x, ψ (eulerLoop q (ε + (k : ℝ) * h) h (N - k) x) * ouQ q (ε + (k : ℝ) * h) x ∂stdGauss d
      have hG0 : G_seq 0 = ∫ x, ψ (eulerFlow q ε (Real.pi / 2) N x) * ouQ q ε x ∂stdGauss d := by
        dsimp [G_seq]; unfold eulerFlow; simp [hN0, h]
      have hGN : G_seq N = ∫ x, ψ x ∂stdGauss d := by
        dsimp [G_seq]; simp only [Nat.sub_self, eulerLoop, hNh, add_sub_cancel]
        refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
        dsimp only; rw [ouQ_pi_div_two hq x, mul_one]
      have htel : G_seq N - G_seq 0 = ∑ k ∈ Finset.range N, (G_seq (k + 1) - G_seq k) := by
        clear hG0 hGN
        induction N with
        | zero => simp
        | succ m ih => rw [Finset.sum_range_succ, ← ih]; ring
      rw [← hGN, ← hG0, htel]
      have hterm : ∀ k ∈ Finset.range N, |G_seq (k + 1) - G_seq k| ≤
          (2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * h ^ 2 := fun k hk => by
        have hklt : k < N := Finset.mem_range.mp hk
        have hsub_eq : N - k = (N - (k + 1)) + 1 := by omega
        have ha_eq : ε + ((k + 1 : ℕ) : ℝ) * h = (ε + (k : ℝ) * h) + h := by push_cast; ring
        have ha_ge : ε ≤ ε + ((k + 1 : ℕ) : ℝ) * h := by
          have : 0 ≤ ((k + 1 : ℕ) : ℝ) * h := mul_nonneg (Nat.cast_nonneg _) hh; linarith
        have ha_le : (ε + ((k + 1 : ℕ) : ℝ) * h) + ((N - (k + 1) : ℕ) : ℝ) * h ≤ Real.pi / 2 := by
          have hcast : ((k + 1 : ℕ) : ℝ) + ((N - (k + 1) : ℕ) : ℝ) = (N : ℝ) := by exact_mod_cast Nat.add_sub_cancel' hklt
          rw [show (ε + ((k + 1 : ℕ) : ℝ) * h) + ((N - (k + 1) : ℕ) : ℝ) * h =
            ε + (((k + 1 : ℕ) : ℝ) + ((N - (k + 1) : ℕ) : ℝ)) * h by ring, hcast, hNh]
          linarith
        obtain ⟨DFk, hDFk_fd, hDFk_bd, hDFk_lip⟩ := backward_euler_C11 hq hε0 hε1.le hM₁ hM₂ hDW_bd hDW_lip
          hL₁ hL₂ hψ_fd hDψ_bd hDψ_lip hh (N - (k + 1)) ha_ge ha_le
        have hmh_le : ((N - (k + 1) : ℕ) : ℝ) * h ≤ Real.pi / 2 := by
          have h1 : ((N - (k + 1) : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.sub_le N (k + 1)
          have h2 : ((N - (k + 1) : ℕ) : ℝ) * h ≤ (N : ℝ) * h := mul_le_mul_of_nonneg_right h1 hh
          linarith only [h2, hNh, hε0]
        have hDFk_B1 : ∀ x, ‖DFk x‖ ≤ B₁ := fun x => le_trans (hDFk_bd x)
          (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith [hM₁, hmh_le])) hL₁)
        have hDFk_B2 : ∀ x₁ x₂, ‖DFk x₁ - DFk x₂‖ ≤ B₂ * ‖x₁ - x₂‖ := fun x₁ x₂ => by
          refine le_trans (hDFk_lip x₁ x₂) (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
          exact mul_le_mul (add_le_add le_rfl (mul_le_mul_of_nonneg_left hmh_le (mul_nonneg hL₁ hM₂)))
            (Real.exp_le_exp.mpr (by nlinarith [hM₁, hmh_le])) (Real.exp_pos _).le (by positivity)
        have herr := one_step_euler_pairing_err hq hM₀ (by dsimp [B₁]; positivity) (by dsimp [B₂]; positivity)
          hDFk_fd (fun x => hψ_bd _) hDFk_B1 hDFk_B2 (θ := ε + (k : ℝ) * h) hh
        rw [ha_eq] at herr
        have hG_match : G_seq (k + 1) - G_seq k =
            (∫ x, ψ (eulerLoop q ((ε + (k : ℝ) * h) + h) h (N - (k + 1)) x) * ouQ q ((ε + (k : ℝ) * h) + h) x ∂stdGauss d) -
            (∫ x, ψ (eulerLoop q ((ε + (k : ℝ) * h) + h) h (N - (k + 1)) (x + h • ouW q (ε + (k : ℝ) * h) x)) *
              ouQ q (ε + (k : ℝ) * h) x ∂stdGauss d) := by
          dsimp [G_seq]; rw [ha_eq, hsub_eq]; rfl
        rw [hG_match]; exact herr
      calc |∑ k ∈ Finset.range N, (G_seq (k + 1) - G_seq k)|
          ≤ ∑ k ∈ Finset.range N, |G_seq (k + 1) - G_seq k| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _k ∈ Finset.range N, ((2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * h ^ 2) :=
            Finset.sum_le_sum hterm
        _ = (N : ℝ) * ((2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * h ^ 2) := by simp
        _ ≤ C_err / (N : ℝ) := by
            dsimp [C_err, h]
            have hsq : (Real.pi / 2 - ε) ^ 2 ≤ (Real.pi / 2) ^ 2 := by
              nlinarith [hε0, hε1, Real.pi_pos]
            have hfac : 0 ≤ (2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) := by
              have := hq.1; dsimp [B₁, B₂]; positivity
            have heq1 : (N : ℝ) * ((2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * ((Real.pi / 2 - ε) / (N : ℝ)) ^ 2) =
                ((2 * B₁ * K * (Real.sqrt d + 1) + (3 / 2) * B₂) * (Real.pi / 2 - ε) ^ 2) / (N : ℝ) := by
              field_simp [hNpos.ne']
            rw [heq1]
            exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsq hfac) hNpos.le
    -- Pass `n → ∞` by DCT!
    have htend_int : Tendsto (fun n : ℕ => ∫ x, ψ (eulerFlow q ε (Real.pi / 2) (2 ^ n) x) * ouQ q ε x ∂stdGauss d)
        atTop (nhds (∫ x, ψ (ouFlowFrom q ε x) * ouQ q ε x ∂stdGauss d)) := by
      have hQ_cont : Continuous (ouQ q ε) := by
        rw [Metric.continuous_iff]; intro x r hr
        refine ⟨r / (K + 1), by positivity, fun y hy => ?_⟩
        rw [Real.dist_eq]; rw [dist_eq_norm] at hy
        calc |ouQ q ε y - ouQ q ε x| ≤ K * ‖y - x‖ := ouQ_lip_x hq ε y x
          _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
          _ < (K + 1) * (r / (K + 1)) := mul_lt_mul_of_pos_left hy (by linarith [hq.1])
          _ = r := mul_div_cancel₀ r (by linarith [hq.1])
      have hflow_cont : ∀ n : ℕ, Continuous (eulerFlow q ε (Real.pi / 2) (2 ^ n)) := fun n => by
        rw [Metric.continuous_iff]; intro x r hr
        unfold eulerFlow
        have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
        simp only [h2n, ↓reduceIte]
        set C := Real.exp (2 * Real.pi * K)
        refine ⟨r / (C + 1), by positivity, fun y hy => ?_⟩
        rw [dist_eq_norm] at hy ⊢
        have hl := eulerLoop_lip hq ε ((Real.pi / 2 - ε) / ((2 ^ n : ℕ) : ℝ)) (2 ^ n) y x
        have heq_e : 4 * K * ((2 ^ n : ℕ) : ℝ) * |(Real.pi / 2 - ε) / ((2 ^ n : ℕ) : ℝ)| = 4 * K * (Real.pi / 2 - ε) := by
          rw [abs_of_nonneg (div_nonneg (by linarith) (Nat.cast_nonneg _)), mul_assoc,
            mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr h2n)]
        rw [heq_e] at hl
        have hC_le : Real.exp (4 * K * (Real.pi / 2 - ε)) ≤ C :=
          Real.exp_le_exp.mpr (by nlinarith [hq.1, hε0])
        calc _ ≤ C * ‖y - x‖ := le_trans hl (mul_le_mul_of_nonneg_right hC_le (norm_nonneg _))
          _ ≤ (C + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
          _ < (C + 1) * (r / (C + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
          _ = r := mul_div_cancel₀ r (by positivity)
      refine tendsto_integral_of_dominated_convergence (fun _ => M₀ * (3 / 2))
        (fun n => ((hψ_cont.comp (hflow_cont n)).mul hQ_cont).aestronglyMeasurable)
        (integrable_const _) (fun n => Filter.Eventually.of_forall fun x => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ ouQ q ε x by linarith [(ouQ_bounds hq ε x).1])]
          exact mul_le_mul (hψ_bd _) (ouQ_bounds hq ε x).2 (by linarith [(ouQ_bounds hq ε x).1]) hM₀)
        (Filter.Eventually.of_forall fun x =>
          ((hψ_cont.continuousAt.tendsto.comp (tendsto_eulerFlow_pow_two hq hε1.le x)).mul tendsto_const_nhds))
    have htend_zero : Tendsto (fun n : ℕ => C_err / ((2 ^ n : ℕ) : ℝ)) atTop (nhds 0) := by
      have h1 : Tendsto (fun n : ℕ => ((2 : ℝ) ^ n)⁻¹) atTop (nhds 0) :=
        tendsto_inv_atTop_zero.comp (tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1 : ℝ) < 2))
      have h2 := h1.const_mul C_err
      rw [mul_zero] at h2
      exact h2.congr fun n => by rw [div_eq_mul_inv]; push_cast; rfl
    have habs_le : |(∫ x, ψ x ∂stdGauss d) - (∫ x, ψ (ouFlowFrom q ε x) * ouQ q ε x ∂stdGauss d)| ≤ 0 :=
      le_of_tendsto_of_tendsto (tendsto_const_nhds.sub htend_int).abs htend_zero (Filter.Eventually.of_forall htele)
    have hzero : (∫ x, ψ x ∂stdGauss d) - (∫ x, ψ (ouFlowFrom q ε x) * ouQ q ε x ∂stdGauss d) = 0 :=
      abs_nonpos_iff.mp habs_le
    linarith
  -- Step 2: Pass `ε_m = (Real.pi / 4) / (m + 1) ↓ 0` by DCT!
  let εSeq : ℕ → ℝ := fun m => (Real.pi / 4) / ((m : ℝ) + 1)
  have hε_pos : ∀ m, 0 < εSeq m := fun m => by dsimp [εSeq]; positivity
  have hε_lt : ∀ m, εSeq m < Real.pi / 2 := fun m => by
    dsimp [εSeq]
    have hm1 : (1 : ℝ) ≤ (m : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) m]
    have h1 : (Real.pi / 4) / ((m : ℝ) + 1) ≤ Real.pi / 4 := div_le_self (by positivity) hm1
    linarith [Real.pi_pos]
  have hε_tend : Tendsto εSeq atTop (nhds 0) := by
    have h1 : Tendsto (fun m : ℕ => ((m : ℝ) + 1)⁻¹) atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    simpa [εSeq, div_eq_mul_inv] using h1.const_mul (Real.pi / 4)
  have hmeas_flow : ∀ m, Measurable (ouFlowFrom q (εSeq m)) := fun m => by
    have hcont_n : ∀ n : ℕ, Continuous (eulerFlow q (εSeq m) (Real.pi / 2) (2 ^ n)) := fun n => by
      rw [Metric.continuous_iff]; intro x r hr
      unfold eulerFlow
      have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
      simp only [h2n, ↓reduceIte]
      set C := Real.exp (2 * Real.pi * K)
      refine ⟨r / (C + 1), by positivity, fun y hy => ?_⟩
      rw [dist_eq_norm] at hy ⊢
      have hl := eulerLoop_lip hq (εSeq m) ((Real.pi / 2 - εSeq m) / ((2 ^ n : ℕ) : ℝ)) (2 ^ n) y x
      have heq_e : 4 * K * ((2 ^ n : ℕ) : ℝ) * |(Real.pi / 2 - εSeq m) / ((2 ^ n : ℕ) : ℝ)| =
          4 * K * (Real.pi / 2 - εSeq m) := by
        rw [abs_of_nonneg (div_nonneg (by linarith [hε_lt m]) (Nat.cast_nonneg _)), mul_assoc,
          mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr h2n)]
      rw [heq_e] at hl
      have hC_le : Real.exp (4 * K * (Real.pi / 2 - εSeq m)) ≤ C :=
        Real.exp_le_exp.mpr (by nlinarith [hq.1, hε_pos m])
      calc _ ≤ C * ‖y - x‖ := le_trans hl (mul_le_mul_of_nonneg_right hC_le (norm_nonneg _))
        _ ≤ (C + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
        _ < (C + 1) * (r / (C + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
        _ = r := mul_div_cancel₀ r (by positivity)
    exact measurable_of_tendsto_metrizable (fun n => (hcont_n n).measurable)
      (tendsto_pi_nhds.mpr fun x => tendsto_eulerFlow_pow_two hq (hε_lt m).le x)
  have hQ_cont : ∀ m, Continuous (ouQ q (εSeq m)) := fun m => by
    rw [Metric.continuous_iff]; intro x r hr
    refine ⟨r / (K + 1), by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hy
    calc |ouQ q (εSeq m) y - ouQ q (εSeq m) x| ≤ K * ‖y - x‖ := ouQ_lip_x hq (εSeq m) y x
      _ ≤ (K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
      _ < (K + 1) * (r / (K + 1)) := mul_lt_mul_of_pos_left hy (by linarith [hq.1])
      _ = r := mul_div_cancel₀ r (by linarith [hq.1])
  have htend_m : Tendsto (fun m : ℕ => ∫ x, ψ (ouFlowFrom q (εSeq m) x) * ouQ q (εSeq m) x ∂stdGauss d)
      atTop (nhds (∫ x, ψ (ouTransportMap q x) * q x ∂stdGauss d)) := by
    refine tendsto_integral_of_dominated_convergence (fun _ => M₀ * (3 / 2))
      (fun m => ((hψ_cont.measurable.comp (hmeas_flow m)).mul (hQ_cont m).measurable).aestronglyMeasurable)
      (integrable_const _) (fun m => Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ ouQ q (εSeq m) x by linarith [(ouQ_bounds hq (εSeq m) x).1])]
        exact mul_le_mul (hψ_bd _) (ouQ_bounds hq (εSeq m) x).2 (by linarith [(ouQ_bounds hq (εSeq m) x).1]) hM₀)
      (Filter.Eventually.of_forall fun x => ?_)
    have hfl : Tendsto (fun m => ouFlowFrom q (εSeq m) x) atTop (nhds (ouTransportMap q x)) := by
      rw [Metric.tendsto_atTop]
      intro r hr
      set Cx := Real.exp (2 * Real.pi * K) * (1 + 2 * Real.pi * K * (‖x‖ + Real.pi / 2 + Real.sqrt d))
      have hCx : 0 < Cx + 1 := by dsimp [Cx]; have := hq.1; positivity
      obtain ⟨M, hM⟩ := Metric.tendsto_atTop.mp hε_tend (r / (Cx + 1)) (by positivity)
      refine ⟨M, fun m hm => ?_⟩
      rw [dist_eq_norm, norm_sub_rev]
      have h1 := ouTransportMap_sub_ouFlowFrom_le hq (hε_pos m).le (hε_lt m).le x
      have h2 : εSeq m < r / (Cx + 1) := by
        have := hM m hm; rwa [Real.dist_eq, sub_zero, abs_of_pos (hε_pos m)] at this
      calc ‖ouTransportMap q x - ouFlowFrom q (εSeq m) x‖ ≤ Cx * εSeq m := h1
        _ ≤ (Cx + 1) * εSeq m := mul_le_mul_of_nonneg_right (by linarith) (hε_pos m).le
        _ < (Cx + 1) * (r / (Cx + 1)) := mul_lt_mul_of_pos_left h2 hCx
        _ = r := mul_div_cancel₀ r hCx.ne'
    have hqt : Tendsto (fun m => ouQ q (εSeq m) x) atTop (nhds (q x)) := by
      rw [Metric.tendsto_atTop]
      intro r hr
      set Cq := K * (‖x‖ + Real.sqrt d)
      have hCq : 0 < Cq + 1 := by dsimp [Cq]; have := hq.1; positivity
      obtain ⟨M, hM⟩ := Metric.tendsto_atTop.mp hε_tend (r / (Cq + 1)) (by positivity)
      refine ⟨M, fun m hm => ?_⟩
      rw [Real.dist_eq, ← ouQ_zero q x]
      have h1 := ouQ_lip_theta hq (εSeq m) 0 x
      rw [sub_zero, abs_of_pos (hε_pos m)] at h1
      have h2 : εSeq m < r / (Cq + 1) := by
        have := hM m hm; rwa [Real.dist_eq, sub_zero, abs_of_pos (hε_pos m)] at this
      calc |ouQ q (εSeq m) x - ouQ q 0 x| ≤ Cq * εSeq m := h1
        _ ≤ (Cq + 1) * εSeq m := mul_le_mul_of_nonneg_right (by linarith) (hε_pos m).le
        _ < (Cq + 1) * (r / (Cq + 1)) := mul_lt_mul_of_pos_left h2 hCq
        _ = r := mul_div_cancel₀ r hCq.ne'
    exact (hψ_cont.continuousAt.tendsto.comp hfl).mul hqt
  have hconst : (fun m : ℕ => ∫ x, ψ (ouFlowFrom q (εSeq m) x) * ouQ q (εSeq m) x ∂stdGauss d) =
      fun _ => ∫ x, ψ x ∂stdGauss d := funext fun m => hstep_eps (εSeq m) (hε_pos m) (hε_lt m)
  rw [hconst] at htend_m
  exact tendsto_nhds_unique htend_m tendsto_const_nhds

/-- Joint measurability of `ouTransportMap (Q θ) x` for any measurable family of OU densities! -/
theorem measurable_ouTransportMap_joint {Θ : Type*} [MeasurableSpace Θ]
    (Q : Θ → EuclideanSpace ℝ (Fin d) → ℝ) (K : Θ → ℝ)
    (hQ_meas : Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => Q p.1 p.2))
    (hQ_ou : ∀ θ, IsOUDensity (Q θ) (K θ)) :
    Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => ouTransportMap (Q p.1) p.2) := by
  have houQ_meas : ∀ a : ℝ, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => ouQ (Q p.1) a p.2) := fun a => by
    have hj : Measurable (fun q : (Θ × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
        Q q.1.1 (Real.cos a • q.1.2 + Real.sin a • q.2)) :=
      hQ_meas.comp ((measurable_fst.comp measurable_fst).prodMk
        (((continuous_const_smul (Real.cos a)).measurable.comp (measurable_snd.comp measurable_fst)).add
          ((continuous_const_smul (Real.sin a)).measurable.comp measurable_snd)))
    exact hj.stronglyMeasurable.integral_prod_right.measurable
  have houG_meas : ∀ a : ℝ, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => ouG (Q p.1) a p.2) := fun a => by
    have hj : Measurable (fun q : (Θ × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
        (Q q.1.1 (Real.cos a • q.1.2 + Real.sin a • q.2) - 1) • q.2) :=
      ((hQ_meas.comp ((measurable_fst.comp measurable_fst).prodMk
        (((continuous_const_smul (Real.cos a)).measurable.comp (measurable_snd.comp measurable_fst)).add
          ((continuous_const_smul (Real.sin a)).measurable.comp measurable_snd)))).sub measurable_const).smul
        measurable_snd
    exact hj.stronglyMeasurable.integral_prod_right.measurable
  have houW_meas : ∀ a : ℝ, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => ouW (Q p.1) a p.2) := fun a =>
    ((houQ_meas a).inv.neg).smul (houG_meas a)
  have hloop_meas : ∀ (k : ℕ) (a h : ℝ),
      Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => eulerLoop (Q p.1) a h k p.2) := by
    intro k; induction k with
    | zero => intro a h; exact measurable_snd
    | succ k ih =>
        intro a h
        have hstep : Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => (p.1, p.2 + h • ouW (Q p.1) a p.2)) :=
          measurable_fst.prodMk (measurable_snd.add ((continuous_const_smul h).measurable.comp (houW_meas a)))
        exact (ih (a + h) h).comp hstep
  have hflow_meas : ∀ n : ℕ,
      Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => eulerFlow (Q p.1) 0 (Real.pi / 2) (2 ^ n) p.2) := fun n => by
    unfold eulerFlow
    have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
    simp only [h2n, ↓reduceIte]
    exact hloop_meas (2 ^ n) 0 ((Real.pi / 2 - 0) / ((2 ^ n : ℕ) : ℝ))
  exact measurable_of_tendsto_metrizable hflow_meas
    (tendsto_pi_nhds.mpr fun p => tendsto_eulerFlow_pow_two (hQ_ou p.1) (by positivity) p.2)

/-- Single-density measurability corollary for `ouTransportMap q`. -/
lemma measurable_ouTransportMap {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K) :
    Measurable (ouTransportMap q) := by
  have houW_cont : ∀ a : ℝ, Continuous (ouW q a) := fun a =>
    Metric.continuous_iff.mpr fun x ε hε => ⟨ε / (4 * K + 1), by have := hq.1; positivity, fun y hy => by
      rw [dist_eq_norm] at hy ⊢
      have hK := hq.1
      calc ‖ouW q a y - ouW q a x‖ ≤ 4 * K * ‖y - x‖ := ouW_lip_x hq a y x
        _ ≤ (4 * K + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
        _ < (4 * K + 1) * (ε / (4 * K + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
        _ = ε := mul_div_cancel₀ ε (by positivity)⟩
  have hloop_cont : ∀ (k : ℕ) (a h : ℝ), Continuous (eulerLoop q a h k) := by
    intro k; induction k with
    | zero => intro a h; exact continuous_id
    | succ k ih =>
        intro a h
        exact (ih (a + h) h).comp (continuous_id.add ((continuous_const_smul h).comp (houW_cont a)))
  have hflow_meas : ∀ n : ℕ, Measurable (eulerFlow q 0 (Real.pi / 2) (2 ^ n)) := fun n => by
    unfold eulerFlow
    have h2n : (2 : ℕ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
    simp only [h2n, ↓reduceIte]
    exact (hloop_cont (2 ^ n) 0 ((Real.pi / 2 - 0) / ((2 ^ n : ℕ) : ℝ))).measurable
  exact measurable_of_tendsto_metrizable hflow_meas
    (tendsto_pi_nhds.mpr fun x => tendsto_eulerFlow_pow_two hq (by positivity) x)

private lemma opNorm_innerSL_flip_le (ξ : EuclideanSpace ℝ (Fin d)) :
    ‖(innerSL ℝ).flip ξ‖ ≤ ‖ξ‖ := by
  refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg ξ) fun v => ?_
  simpa only [Real.norm_eq_abs, ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_comm] using
    abs_real_inner_le_norm ξ v

private lemma integral_ouTransportMap_cos {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ}
    (hq : IsOUDensity q K) (ξ : EuclideanSpace ℝ (Fin d)) :
    ∫ x, Real.cos (inner ℝ (ouTransportMap q x) ξ) * q x ∂stdGauss d =
      ∫ x, Real.cos (inner ℝ x ξ) ∂stdGauss d := by
  have hfl := opNorm_innerSL_flip_le ξ
  refine integral_ouTransportMap_C11 hq (ψ := fun x => Real.cos (inner ℝ x ξ))
    (Dψ := fun x => (-(Real.sin (inner ℝ x ξ))) • (innerSL ℝ).flip ξ)
    (M₀ := 1) (L₁ := ‖ξ‖) (L₂ := ‖ξ‖ ^ 2) zero_le_one (norm_nonneg ξ) (sq_nonneg ‖ξ‖)
    (fun x => by
      have h1 := (Real.hasDerivAt_cos (inner ℝ x ξ)).comp_hasFDerivAt x ((innerSL ℝ).flip ξ).hasFDerivAt
      exact h1.congr_fderiv (by
        ext v; simp only [smul_apply, ContinuousLinearMap.flip_apply, innerSL_apply_apply, smul_eq_mul, neg_mul]))
    (fun x => Real.abs_cos_le_one _)
    (fun x => by
      rw [norm_smul, Real.norm_eq_abs, abs_neg]
      calc |Real.sin (inner ℝ x ξ)| * ‖(innerSL ℝ).flip ξ‖ ≤ 1 * ‖ξ‖ :=
            mul_le_mul (Real.abs_sin_le_one _) hfl (norm_nonneg _) zero_le_one
        _ = ‖ξ‖ := one_mul _)
    (fun x₁ x₂ => by
      have hsub : (-(Real.sin (inner ℝ x₁ ξ))) • (innerSL ℝ).flip ξ -
          (-(Real.sin (inner ℝ x₂ ξ))) • (innerSL ℝ).flip ξ =
          (-Real.sin (inner ℝ x₁ ξ) - -Real.sin (inner ℝ x₂ ξ)) • (innerSL ℝ).flip ξ := by
        ext v; simp only [sub_apply, smul_apply, smul_eq_mul]; ring
      rw [hsub, norm_smul, Real.norm_eq_abs]
      have hsin : |-Real.sin (inner ℝ x₁ ξ) - -Real.sin (inner ℝ x₂ ξ)| ≤ ‖ξ‖ * ‖x₁ - x₂‖ := by
        rw [show -Real.sin (inner ℝ x₁ ξ) - -Real.sin (inner ℝ x₂ ξ) =
          -(Real.sin (inner ℝ x₁ ξ) - Real.sin (inner ℝ x₂ ξ)) by ring, abs_neg]
        have hs : |Real.sin (inner ℝ x₁ ξ) - Real.sin (inner ℝ x₂ ξ)| ≤ |inner ℝ x₁ ξ - inner ℝ x₂ ξ| := by
          simpa [Real.dist_eq] using Real.lipschitzWith_sin.dist_le_mul (inner ℝ x₁ ξ) (inner ℝ x₂ ξ)
        rw [← inner_sub_left] at hs
        have hin : |inner ℝ (x₁ - x₂) ξ| ≤ ‖ξ‖ * ‖x₁ - x₂‖ := by
          rw [mul_comm]; exact abs_real_inner_le_norm (x₁ - x₂) ξ
        exact le_trans hs hin
      calc |-Real.sin (inner ℝ x₁ ξ) - -Real.sin (inner ℝ x₂ ξ)| * ‖(innerSL ℝ).flip ξ‖
          ≤ (‖ξ‖ * ‖x₁ - x₂‖) * ‖ξ‖ := mul_le_mul hsin hfl (norm_nonneg _) (by positivity)
        _ = ‖ξ‖ ^ 2 * ‖x₁ - x₂‖ := by ring)

private lemma integral_ouTransportMap_sin {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ}
    (hq : IsOUDensity q K) (ξ : EuclideanSpace ℝ (Fin d)) :
    ∫ x, Real.sin (inner ℝ (ouTransportMap q x) ξ) * q x ∂stdGauss d =
      ∫ x, Real.sin (inner ℝ x ξ) ∂stdGauss d := by
  have hfl := opNorm_innerSL_flip_le ξ
  refine integral_ouTransportMap_C11 hq (ψ := fun x => Real.sin (inner ℝ x ξ))
    (Dψ := fun x => (Real.cos (inner ℝ x ξ)) • (innerSL ℝ).flip ξ)
    (M₀ := 1) (L₁ := ‖ξ‖) (L₂ := ‖ξ‖ ^ 2) zero_le_one (norm_nonneg ξ) (sq_nonneg ‖ξ‖)
    (fun x => by
      have h1 := (Real.hasDerivAt_sin (inner ℝ x ξ)).comp_hasFDerivAt x ((innerSL ℝ).flip ξ).hasFDerivAt
      exact h1.congr_fderiv (by
        ext v; simp only [smul_apply, ContinuousLinearMap.flip_apply, innerSL_apply_apply, smul_eq_mul]))
    (fun x => Real.abs_sin_le_one _)
    (fun x => by
      rw [norm_smul, Real.norm_eq_abs]
      calc |Real.cos (inner ℝ x ξ)| * ‖(innerSL ℝ).flip ξ‖ ≤ 1 * ‖ξ‖ :=
            mul_le_mul (Real.abs_cos_le_one _) hfl (norm_nonneg _) zero_le_one
        _ = ‖ξ‖ := one_mul _)
    (fun x₁ x₂ => by
      have hsub : (Real.cos (inner ℝ x₁ ξ)) • (innerSL ℝ).flip ξ -
          (Real.cos (inner ℝ x₂ ξ)) • (innerSL ℝ).flip ξ =
          (Real.cos (inner ℝ x₁ ξ) - Real.cos (inner ℝ x₂ ξ)) • (innerSL ℝ).flip ξ := by
        ext v; simp only [sub_apply, smul_apply, smul_eq_mul]; ring
      rw [hsub, norm_smul, Real.norm_eq_abs]
      have hcos : |Real.cos (inner ℝ x₁ ξ) - Real.cos (inner ℝ x₂ ξ)| ≤ ‖ξ‖ * ‖x₁ - x₂‖ := by
        have hc : |Real.cos (inner ℝ x₁ ξ) - Real.cos (inner ℝ x₂ ξ)| ≤ |inner ℝ x₁ ξ - inner ℝ x₂ ξ| := by
          simpa [Real.dist_eq] using Real.lipschitzWith_cos.dist_le_mul (inner ℝ x₁ ξ) (inner ℝ x₂ ξ)
        rw [← inner_sub_left] at hc
        have hin : |inner ℝ (x₁ - x₂) ξ| ≤ ‖ξ‖ * ‖x₁ - x₂‖ := by
          rw [mul_comm]; exact abs_real_inner_le_norm (x₁ - x₂) ξ
        exact le_trans hc hin
      calc |Real.cos (inner ℝ x₁ ξ) - Real.cos (inner ℝ x₂ ξ)| * ‖(innerSL ℝ).flip ξ‖
          ≤ (‖ξ‖ * ‖x₁ - x₂‖) * ‖ξ‖ := mul_le_mul hcos hfl (norm_nonneg _) (by positivity)
        _ = ‖ξ‖ ^ 2 * ‖x₁ - x₂‖ := by ring)

/-- **Kim–Milman Reverse OU Pushforward Theorem**:
For any `IsOUDensity q K`, the deterministic measurable map `ouTransportMap q` pushes the
tilted Gaussian measure `(stdGauss d).withDensity (fun x => ENNReal.ofReal (q x))` EXACTLY
onto `stdGauss d`! -/
theorem ouTransportMap_pushforward {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K) :
    ((stdGauss d).withDensity (fun x => ENNReal.ofReal (q x))).map (ouTransportMap q) = stdGauss d := by
  set μ := (stdGauss d).withDensity (fun x => ENNReal.ofReal (q x))
  have hT_meas : Measurable (ouTransportMap q) := measurable_ouTransportMap hq
  have hq_meas : Measurable (fun x => ENNReal.ofReal (q x)) :=
    ENNReal.continuous_ofReal.measurable.comp hq.continuous.measurable
  have hμ_prob : IsProbabilityMeasure μ := by
    refine ⟨?_⟩
    dsimp [μ]
    rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    have hq_int : Integrable q (stdGauss d) :=
      Integrable.mono' (integrable_const (3 / 2 : ℝ)) hq.continuous.aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => by
          rw [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ q x by linarith [(hq.2.1 x).1])]; exact (hq.2.1 x).2)
    have hq_nn : (0 : EuclideanSpace ℝ (Fin d) → ℝ) ≤ᵐ[stdGauss d] q :=
      Filter.Eventually.of_forall fun x => show 0 ≤ q x by linarith [(hq.2.1 x).1]
    have h1 := ofReal_integral_eq_lintegral_ofReal hq_int hq_nn
    rw [← h1, hq.2.2.1, ENNReal.ofReal_one]
  have hmap_prob : IsProbabilityMeasure (μ.map (ouTransportMap q)) :=
    ⟨by rw [Measure.map_apply hT_meas MeasurableSet.univ]; simp⟩
  -- Prove `charFun (μ.map (ouTransportMap q)) = charFun (stdGauss d)` via `cos ⟨·, ξ⟩` & `sin ⟨·, ξ⟩`!
  refine Measure.ext_of_charFun (funext fun ξ => ?_)
  rw [charFun_apply, charFun_apply]
  have hcont_exp : Continuous (fun x : EuclideanSpace ℝ (Fin d) => Complex.exp (↑(inner ℝ x ξ) * Complex.I)) :=
    Complex.continuous_exp.comp
      ((Complex.continuous_ofReal.comp ((innerSL ℝ).flip ξ).continuous).mul continuous_const)
  rw [MeasureTheory.integral_map hT_meas.aemeasurable hcont_exp.aestronglyMeasurable]
  have hcos_eq := integral_ouTransportMap_cos hq ξ
  have hsin_eq := integral_ouTransportMap_sin hq ξ
  -- Convert `∫ ... ∂μ` to `∫ q x • ... ∂stdGauss d`!
  dsimp [μ]
  rw [integral_withDensity_eq_integral_toReal_smul hq_meas (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  have hsm : ∀ x, (ENNReal.ofReal (q x)).toReal • Complex.exp (↑(inner ℝ (ouTransportMap q x) ξ) * Complex.I) =
      Complex.ofReal (Real.cos (inner ℝ (ouTransportMap q x) ξ) * q x) +
        Complex.ofReal (Real.sin (inner ℝ (ouTransportMap q x) ξ) * q x) * Complex.I := fun x => by
    rw [ENNReal.toReal_ofReal (by linarith [(hq.2.1 x).1]), Complex.real_smul,
      Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast; ring
  have hrhs : ∀ x, Complex.exp (↑(inner ℝ x ξ) * Complex.I) =
      Complex.ofReal (Real.cos (inner ℝ x ξ)) + Complex.ofReal (Real.sin (inner ℝ x ξ)) * Complex.I := fun x => by
    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  have hint_c1 : Integrable (fun x => Real.cos (inner ℝ (ouTransportMap q x) ξ) * q x) (stdGauss d) :=
    Integrable.mono' (integrable_const (3 / 2 : ℝ))
      (((Real.continuous_cos.measurable.comp (((innerSL ℝ).flip ξ).continuous.measurable.comp hT_meas)).mul
        hq.continuous.measurable).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ q x by linarith [(hq.2.1 x).1])]
        calc _ ≤ 1 * (3 / 2) := mul_le_mul (Real.abs_cos_le_one _) (hq.2.1 x).2 (by linarith [(hq.2.1 x).1]) zero_le_one
          _ = 3 / 2 := one_mul _)
  have hint_s1 : Integrable (fun x => Real.sin (inner ℝ (ouTransportMap q x) ξ) * q x) (stdGauss d) :=
    Integrable.mono' (integrable_const (3 / 2 : ℝ))
      (((Real.continuous_sin.measurable.comp (((innerSL ℝ).flip ξ).continuous.measurable.comp hT_meas)).mul
        hq.continuous.measurable).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (show 0 ≤ q x by linarith [(hq.2.1 x).1])]
        calc _ ≤ 1 * (3 / 2) := mul_le_mul (Real.abs_sin_le_one _) (hq.2.1 x).2 (by linarith [(hq.2.1 x).1]) zero_le_one
          _ = 3 / 2 := one_mul _)
  have hint_c2 : Integrable (fun x => Real.cos (inner ℝ x ξ)) (stdGauss d) :=
    Integrable.mono' (integrable_const (1 : ℝ))
      (Real.continuous_cos.comp ((innerSL ℝ).flip ξ).continuous).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => Real.abs_cos_le_one _)
  have hint_s2 : Integrable (fun x => Real.sin (inner ℝ x ξ)) (stdGauss d) :=
    Integrable.mono' (integrable_const (1 : ℝ))
      (Real.continuous_sin.comp ((innerSL ℝ).flip ξ).continuous).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => Real.abs_sin_le_one _)
  have hint_c1C : Integrable (fun x => (Complex.ofReal (Real.cos (inner ℝ (ouTransportMap q x) ξ) * q x))) (stdGauss d) :=
    hint_c1.ofReal
  have hint_s1C : Integrable (fun x => (Complex.ofReal (Real.sin (inner ℝ (ouTransportMap q x) ξ) * q x)) * Complex.I) (stdGauss d) :=
    hint_s1.ofReal.mul_const Complex.I
  have hint_c2C : Integrable (fun x => (Complex.ofReal (Real.cos (inner ℝ x ξ)))) (stdGauss d) :=
    hint_c2.ofReal
  have hint_s2C : Integrable (fun x => (Complex.ofReal (Real.sin (inner ℝ x ξ))) * Complex.I) (stdGauss d) :=
    hint_s2.ofReal.mul_const Complex.I
  simp_rw [hsm, hrhs]
  rw [integral_add hint_c1C hint_s1C, integral_add hint_c2C hint_s2C,
      integral_mul_const, integral_mul_const]
  have hc1 := Complex.ofRealCLM.integral_comp_comm hint_c1
  have hs1 := Complex.ofRealCLM.integral_comp_comm hint_s1
  have hc2 := Complex.ofRealCLM.integral_comp_comm hint_c2
  have hs2 := Complex.ofRealCLM.integral_comp_comm hint_s2
  simp only [Complex.ofRealCLM_apply] at hc1 hs1 hc2 hs2
  rw [hc1, hs1, hc2, hs2, hcos_eq, hsin_eq]

/-- Convenient real-integral form of `ouTransportMap_pushforward`:
for any bounded measurable `φ : ℝ^d → ℝ`, `∫ φ (ouTransportMap q x) * q x ∂stdGauss d = ∫ φ x ∂stdGauss d`! -/
theorem integral_ouTransportMap_eq {q : EuclideanSpace ℝ (Fin d) → ℝ} {K : ℝ} (hq : IsOUDensity q K)
    {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ_meas : Measurable φ) {M : ℝ} (_hφ_bd : ∀ x, |φ x| ≤ M) :
    ∫ x, φ (ouTransportMap q x) * q x ∂stdGauss d = ∫ x, φ x ∂stdGauss d := by
  have hT_meas := measurable_ouTransportMap hq
  have hq_meas : Measurable (fun x => ENNReal.ofReal (q x)) :=
    ENNReal.continuous_ofReal.measurable.comp hq.continuous.measurable
  have hpush := ouTransportMap_pushforward hq
  have hmap := MeasureTheory.integral_map (μ := (stdGauss d).withDensity (fun x => ENNReal.ofReal (q x)))
    hT_meas.aemeasurable hφ_meas.aestronglyMeasurable (f := φ)
  rw [hpush] at hmap
  rw [hmap, integral_withDensity_eq_integral_toReal_smul hq_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  dsimp only
  rw [ENNReal.toReal_ofReal (by linarith [(hq.2.1 x).1]), smul_eq_mul, mul_comm]

end Pushforward

end ML2BCO
