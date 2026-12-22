module

public import ML2BCOLean.ConvexBall

/-!
# Radial Extension for Bounded Convex Losses (Section 5.1)

Implements the Fokkema–van der Hoeven–Lattimore–Mayo radial extension (Eq. (36) / `eq:extension`):
- `δ = 10^-5 G`, `b₀ = 1 - δ`, `r(x) = max 1 (‖x‖ / b₀)`, `π x = r(x)⁻¹ • x`,
  `P(x) = 2 (r(x) - 1) / δ`, `e(x) = r(x) f(π x) + P(x)`, `f₀ = inf_{b₀ B} f`.
- Proves global convexity, global `10 / δ`-Lipschitzness, `0 ≤ f₀ - f_* ≤ δ`, attainment of
  `f₀` on `b₀ B`, `e ≥ f₀ + P`, `e ≥ f ∘ π`, `min e = f₀`, and `P(x) ≤ 10 ⇒ ‖x‖ ≤ 2`.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped BigOperators ENNReal NNReal

namespace ML2BCO

section RadialExtensionDefs

variable {d : ℕ}

/-- Shrinking margin `δ = 10^-5 G` (Section 5.1). -/
noncomputable def radDelta (G : ℝ) : ℝ := G / 100000

/-- Shrunk ball radius `b₀ = 1 - δ`. -/
noncomputable def radBase (G : ℝ) : ℝ := 1 - radDelta G

/-- Gauge `r(x) = max 1 (‖x‖ / b₀)`. -/
noncomputable def radScale (G : ℝ) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  max 1 (‖x‖ / radBase G)

/-- Radial projection `π x = r(x)⁻¹ • x` onto `b₀ B`. -/
noncomputable def radProj (G : ℝ) (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (radScale G x)⁻¹ • x

/-- Known radial penalty `P(x) = 2 (r(x) - 1) / δ`. -/
noncomputable def radPenalty (G : ℝ) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  2 * (radScale G x - 1) / radDelta G

/-- Radial extension `e(x) = r(x) f(π x) + P(x)` (Eq. (36)). -/
noncomputable def radExt (f : EuclideanSpace ℝ (Fin d) → ℝ) (G : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  radScale G x * f (radProj G x) + radPenalty G x

/-- Minimum value `f₀ = inf_{b₀ B} f`. -/
noncomputable def radMin (f : EuclideanSpace ℝ (Fin d) → ℝ) (G : ℝ) : ℝ :=
  ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G), f x.1

lemma radDelta_pos {G : ℝ} (hG0 : 0 < G) : 0 < radDelta G := by
  unfold radDelta; positivity

lemma radDelta_le_half {G : ℝ} (hG1 : G ≤ 1) : radDelta G ≤ 1 / 2 := by
  unfold radDelta; linarith

lemma radBase_ge_half {G : ℝ} (hG1 : G ≤ 1) : 1 / 2 ≤ radBase G := by
  unfold radBase radDelta; linarith

lemma radBase_pos {G : ℝ} (hG1 : G ≤ 1) : 0 < radBase G := by
  linarith [radBase_ge_half hG1]

lemma radBase_lt_one {G : ℝ} (hG0 : 0 < G) : radBase G < 1 := by
  unfold radBase; linarith [radDelta_pos hG0]

lemma one_le_radScale (G : ℝ) (x : EuclideanSpace ℝ (Fin d)) : 1 ≤ radScale G x :=
  le_max_left _ _

lemma radScale_pos (G : ℝ) (x : EuclideanSpace ℝ (Fin d)) : 0 < radScale G x :=
  lt_of_lt_of_le zero_lt_one (one_le_radScale G x)

lemma norm_le_radBase_mul_radScale {G : ℝ} (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    ‖x‖ ≤ radBase G * radScale G x := by
  have hb := radBase_pos hG1
  have h1 : ‖x‖ / radBase G ≤ radScale G x := le_max_right _ _
  have := (div_le_iff₀ hb).mp h1
  linarith

lemma norm_radProj_le {G : ℝ} (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    ‖radProj G x‖ ≤ radBase G := by
  unfold radProj
  have hr := radScale_pos G x
  rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hr.le), inv_mul_le_iff₀ hr]
  have := norm_le_radBase_mul_radScale hG1 x
  linarith

lemma radProj_mem_shrunkBall {G : ℝ} (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    radProj G x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G) := by
  simpa [Metric.mem_closedBall, dist_zero_right] using norm_radProj_le hG1 x

lemma radProj_mem_unitBall {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    radProj G x ∈ UnitBall d :=
  mem_unitBall_iff.mpr (le_trans (norm_radProj_le hG1 x) (radBase_lt_one hG0).le)

lemma radScale_eq_one_of_le {G : ℝ} (hG1 : G ≤ 1) {x : EuclideanSpace ℝ (Fin d)}
    (hx : ‖x‖ ≤ radBase G) : radScale G x = 1 := by
  unfold radScale
  have h1 : ‖x‖ / radBase G ≤ 1 := (div_le_one (radBase_pos hG1)).mpr hx
  exact max_eq_left h1

lemma radProj_eq_self_of_le {G : ℝ} (hG1 : G ≤ 1) {x : EuclideanSpace ℝ (Fin d)}
    (hx : ‖x‖ ≤ radBase G) : radProj G x = x := by
  unfold radProj; rw [radScale_eq_one_of_le hG1 hx, inv_one, one_smul]

lemma radPenalty_nonneg {G : ℝ} (hG0 : 0 < G) (x : EuclideanSpace ℝ (Fin d)) :
    0 ≤ radPenalty G x := by
  unfold radPenalty
  exact div_nonneg (by linarith [one_le_radScale G x]) (radDelta_pos hG0).le

lemma radPenalty_eq_zero_of_le {G : ℝ} (hG1 : G ≤ 1) {x : EuclideanSpace ℝ (Fin d)}
    (hx : ‖x‖ ≤ radBase G) : radPenalty G x = 0 := by
  unfold radPenalty; rw [radScale_eq_one_of_le hG1 hx]; simp

lemma radExt_eq_of_le {f : EuclideanSpace ℝ (Fin d) → ℝ} {G : ℝ} (hG1 : G ≤ 1)
    {x : EuclideanSpace ℝ (Fin d)} (hx : ‖x‖ ≤ radBase G) :
    radExt f G x = f x := by
  unfold radExt
  rw [radScale_eq_one_of_le hG1 hx, radProj_eq_self_of_le hG1 hx, radPenalty_eq_zero_of_le hG1 hx]
  ring

lemma radScale_lipschitz {G : ℝ} (hG1 : G ≤ 1) (x y : EuclideanSpace ℝ (Fin d)) :
    |radScale G x - radScale G y| ≤ (radBase G)⁻¹ * ‖x - y‖ := by
  have hb := radBase_pos hG1
  unfold radScale
  have hmax : |max (1 : ℝ) (‖x‖ / radBase G) - max 1 (‖y‖ / radBase G)| ≤
      |‖x‖ / radBase G - ‖y‖ / radBase G| := by
    rw [max_comm (1 : ℝ), max_comm (1 : ℝ)]
    exact abs_max_sub_max_le_abs (‖x‖ / radBase G) (‖y‖ / radBase G) 1
  calc |max (1 : ℝ) (‖x‖ / radBase G) - max 1 (‖y‖ / radBase G)|
      ≤ |‖x‖ / radBase G - ‖y‖ / radBase G| := hmax
    _ = (radBase G)⁻¹ * |‖x‖ - ‖y‖| := by
        rw [← sub_div, abs_div, abs_of_pos hb, div_eq_inv_mul]
    _ ≤ (radBase G)⁻¹ * ‖x - y‖ :=
        mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le x y) (inv_nonneg.mpr hb.le)

lemma radPenalty_lipschitz {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x y : EuclideanSpace ℝ (Fin d)) :
    |radPenalty G x - radPenalty G y| ≤ (2 / (radBase G * radDelta G)) * ‖x - y‖ := by
  have hδ := radDelta_pos hG0
  have hb := radBase_pos hG1
  unfold radPenalty
  have hsub : 2 * (radScale G x - 1) / radDelta G - 2 * (radScale G y - 1) / radDelta G =
      (2 / radDelta G) * (radScale G x - radScale G y) := by ring
  rw [hsub, abs_mul, abs_of_pos (div_pos (by norm_num) hδ)]
  calc (2 / radDelta G) * |radScale G x - radScale G y|
      ≤ (2 / radDelta G) * ((radBase G)⁻¹ * ‖x - y‖) :=
        mul_le_mul_of_nonneg_left (radScale_lipschitz hG1 x y) (by positivity)
    _ = (2 / (radBase G * radDelta G)) * ‖x - y‖ := by
        field_simp [hb.ne', hδ.ne']

lemma radScale_convexOn {G : ℝ} (hG1 : G ≤ 1) : ConvexOn ℝ Set.univ (radScale (d := d) G) := by
  have hb := radBase_pos hG1
  refine ⟨convex_univ, fun x _ y _ a b ha hb_nn hab => ?_⟩
  simp only [smul_eq_mul]
  unfold radScale
  apply max_le
  · have h1 : (1 : ℝ) ≤ max 1 (‖x‖ / radBase G) := le_max_left _ _
    have h2 : (1 : ℝ) ≤ max 1 (‖y‖ / radBase G) := le_max_left _ _
    nlinarith
  · calc ‖a • x + b • y‖ / radBase G
        ≤ (‖a • x‖ + ‖b • y‖) / radBase G := div_le_div_of_nonneg_right (norm_add_le _ _) hb.le
      _ = a * (‖x‖ / radBase G) + b * (‖y‖ / radBase G) := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg ha, Real.norm_of_nonneg hb_nn]; ring
      _ ≤ a * max 1 (‖x‖ / radBase G) + b * max 1 (‖y‖ / radBase G) := by
          gcongr <;> exact le_max_right _ _

lemma radPenalty_convexOn {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) :
    ConvexOn ℝ Set.univ (radPenalty (d := d) G) := by
  have hδ := radDelta_pos hG0
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  unfold radPenalty
  have hc := (radScale_convexOn hG1).2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
  simp only [smul_eq_mul] at hc
  have h1 : radScale G (a • x + b • y) - 1 ≤ a * (radScale G x - 1) + b * (radScale G y - 1) := by
    nlinarith
  have h2 := mul_le_mul_of_nonneg_left h1 (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) hδ.le)
  have heq : 2 / radDelta G * (a * (radScale G x - 1) + b * (radScale G y - 1)) =
      a * (2 * (radScale G x - 1) / radDelta G) + b * (2 * (radScale G y - 1) / radDelta G) := by ring
  have heql : 2 / radDelta G * (radScale G (a • x + b • y) - 1) =
      2 * (radScale G (a • x + b • y) - 1) / radDelta G := by ring
  linarith

lemma continuous_radScale {G : ℝ} : Continuous (radScale (d := d) G) :=
  continuous_const.max (continuous_norm.div_const _)

lemma continuous_radPenalty {G : ℝ} : Continuous (radPenalty (d := d) G) :=
  (continuous_const.mul (continuous_radScale.sub continuous_const)).div_const _

lemma continuous_radProj {G : ℝ} : Continuous (radProj (d := d) G) :=
  (continuous_radScale.inv₀ fun x => (radScale_pos G x).ne').smul continuous_id

/-- Monotonicity of the perspective expression `s f(s⁻¹ x) + 2(s - 1)/δ` for `s ≥ r(x)`. -/
lemma radExt_le_perspective {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d))
    {t : ℝ} (ht : radScale G x ≤ t) :
    radExt f G x ≤ t * f (t⁻¹ • x) + 2 * (t - 1) / radDelta G := by
  set δ := radDelta G
  set b₀ := radBase G
  set s := radScale G x
  have hδ : 0 < δ := radDelta_pos hG0
  have hδ1 : δ < 1 := by unfold δ radDelta; linarith
  have hb₀ : 0 < b₀ := radBase_pos hG1
  have hs : 1 ≤ s := one_le_radScale G x
  have hs_pos : 0 < s := by linarith
  have ht_pos : 0 < t := lt_of_lt_of_le hs_pos ht
  have hx_s : ‖s⁻¹ • x‖ ≤ 1 - δ := norm_radProj_le hG1 x
  have hx_t : ‖t⁻¹ • x‖ ≤ 1 - δ := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr ht_pos.le), inv_mul_le_iff₀ ht_pos]
    calc ‖x‖ ≤ b₀ * s := norm_le_radBase_mul_radScale hG1 x
      _ ≤ b₀ * t := mul_le_mul_of_nonneg_left ht hb₀.le
      _ = t * (1 - δ) := by dsimp [b₀, radBase]; ring
  have hlip := convex_lipschitz_on_shrunkBall hf.2.1 (fun y hy => hf.2.2 y hy) hδ hx_s hx_t
  have hdist : ‖s⁻¹ • x - t⁻¹ • x‖ ≤ (t - s) / t := by
    rw [← sub_smul, norm_smul, Real.norm_of_nonneg (by
      have : t⁻¹ ≤ s⁻¹ := inv_anti₀ hs_pos ht
      linarith)]
    have hnormx : ‖x‖ ≤ s := by
      have hb1 : b₀ ≤ 1 := (radBase_lt_one hG0).le
      calc ‖x‖ ≤ b₀ * s := norm_le_radBase_mul_radScale hG1 x
        _ ≤ 1 * s := mul_le_mul_of_nonneg_right hb1 hs_pos.le
        _ = s := one_mul s
    calc (s⁻¹ - t⁻¹) * ‖x‖ ≤ (s⁻¹ - t⁻¹) * s :=
          mul_le_mul_of_nonneg_left hnormx (by linarith [inv_anti₀ hs_pos ht])
      _ = (t - s) / t := by field_simp [hs_pos.ne', ht_pos.ne']
  have hdiff_f : s * (f (s⁻¹ • x) - f (t⁻¹ • x)) ≤ (t - s) / δ := by
    have h1 : f (s⁻¹ • x) - f (t⁻¹ • x) ≤ (1 / δ) * ‖s⁻¹ • x - t⁻¹ • x‖ :=
      le_trans (le_abs_self _) hlip
    have h2 : s * (f (s⁻¹ • x) - f (t⁻¹ • x)) ≤ s * ((1 / δ) * ((t - s) / t)) :=
      mul_le_mul_of_nonneg_left (le_trans h1 (mul_le_mul_of_nonneg_left hdist (by positivity))) hs_pos.le
    have hst : s / t ≤ 1 := (div_le_one ht_pos).mpr ht
    have h3 : s * ((1 / δ) * ((t - s) / t)) = (s / t) * ((t - s) / δ) := by ring
    have h4 : (s / t) * ((t - s) / δ) ≤ 1 * ((t - s) / δ) :=
      mul_le_mul_of_nonneg_right hst (div_nonneg (by linarith) hδ.le)
    linarith
  have hft_nn : 0 ≤ f (t⁻¹ • x) := (hf.2.2 _ (mem_unitBall_iff.mpr (by linarith))).1
  have hts_nn : 0 ≤ (t - s) * f (t⁻¹ • x) := mul_nonneg (by linarith) hft_nn
  unfold radExt radPenalty radProj
  change s * f (s⁻¹ • x) + 2 * (s - 1) / δ ≤ t * f (t⁻¹ • x) + 2 * (t - 1) / δ
  have hpen : 2 * (t - 1) / δ - 2 * (s - 1) / δ = 2 * ((t - s) / δ) := by ring
  have hnn_ts : 0 ≤ (t - s) / δ := div_nonneg (by linarith) hδ.le
  linarith

/-- Global convexity of the radial extension `e` on `ℝ^d`. -/
lemma radExt_convexOn {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) :
    ConvexOn ℝ Set.univ (radExt f G) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  set s₁ := radScale G x
  set s₂ := radScale G y
  set s := a * s₁ + b * s₂
  have hs₁ : 1 ≤ s₁ := one_le_radScale G x
  have hs₂ : 1 ≤ s₂ := one_le_radScale G y
  have hs_ge1 : 1 ≤ s := by nlinarith
  have hs_pos : 0 < s := by linarith
  have hs_ge : radScale G (a • x + b • y) ≤ s := by
    have hsc := (radScale_convexOn hG1).2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
    simpa [smul_eq_mul, s₁, s₂, s] using hsc
  have hcomb : s⁻¹ • (a • x + b • y) =
      (a * s₁ / s) • radProj G x + (b * s₂ / s) • radProj G y := by
    unfold radProj
    have hs1_ne : s₁ ≠ 0 := by linarith
    have hs2_ne : s₂ ≠ 0 := by linarith
    have h1 : (a * s₁ / s) • (s₁⁻¹ • x) = (s⁻¹ * a) • x := by
      rw [smul_smul]; congr 1; field_simp [hs1_ne, hs_pos.ne']
    have h2 : (b * s₂ / s) • (s₂⁻¹ • y) = (s⁻¹ * b) • y := by
      rw [smul_smul]; congr 1; field_simp [hs2_ne, hs_pos.ne']
    rw [smul_add, smul_smul, smul_smul, h1, h2]
  have hwt1 : 0 ≤ a * s₁ / s := div_nonneg (mul_nonneg ha (by linarith)) hs_pos.le
  have hwt2 : 0 ≤ b * s₂ / s := div_nonneg (mul_nonneg hb (by linarith)) hs_pos.le
  have hwt_sum : a * s₁ / s + b * s₂ / s = 1 := by
    rw [← add_div, div_self hs_pos.ne']
  have hconv := hf.2.1.2 (radProj_mem_unitBall hG0 hG1 x) (radProj_mem_unitBall hG0 hG1 y)
    hwt1 hwt2 hwt_sum
  simp only [smul_eq_mul] at hconv
  have hpersp := radExt_le_perspective hf hG0 hG1 (a • x + b • y) hs_ge
  rw [hcomb] at hpersp
  have hmul := mul_le_mul_of_nonneg_left hconv hs_pos.le
  have hsimp_f : s * ((a * s₁ / s) * f (radProj G x) + (b * s₂ / s) * f (radProj G y)) =
      a * (s₁ * f (radProj G x)) + b * (s₂ * f (radProj G y)) := by
    field_simp [hs_pos.ne']
  have hsimp_p : 2 * (s - 1) / radDelta G =
      a * radPenalty G x + b * radPenalty G y := by
    unfold radPenalty
    have : s - 1 = a * (s₁ - 1) + b * (s₂ - 1) := by dsimp [s]; nlinarith
    rw [this]; ring
  unfold radExt at hpersp ⊢
  linarith

/-- Global `10 / δ`-Lipschitzness of `radExt f G` on `ℝ^d`. -/
lemma radExt_lipschitz {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x y : EuclideanSpace ℝ (Fin d)) :
    |radExt f G x - radExt f G y| ≤ (10 / radDelta G) * ‖x - y‖ := by
  set δ := radDelta G
  set b₀ := radBase G
  have hδ : 0 < δ := radDelta_pos hG0
  have hδ1 : δ < 1 := by unfold δ radDelta; linarith
  have hb₀ : 1 / 2 ≤ b₀ := radBase_ge_half hG1
  have hb₀_pos : 0 < b₀ := by linarith
  suffices h1 : ∀ u v : EuclideanSpace ℝ (Fin d),
      radExt f G u - radExt f G v ≤ (10 / δ) * ‖u - v‖ by
    rw [abs_le]
    exact ⟨by have := h1 y x; rw [norm_sub_rev] at this; linarith, h1 x y⟩
  intro u v
  set s := max (radScale G u) (radScale G v)
  have hs_u : radScale G u ≤ s := le_max_left _ _
  have hs_v : radScale G v ≤ s := le_max_right _ _
  have hs_pos : 0 < s := lt_of_lt_of_le (radScale_pos G u) hs_u
  have hsu_norm : ‖s⁻¹ • u‖ ≤ 1 - δ := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hs_pos.le), inv_mul_le_iff₀ hs_pos]
    calc ‖u‖ ≤ b₀ * radScale G u := norm_le_radBase_mul_radScale hG1 u
      _ ≤ b₀ * s := mul_le_mul_of_nonneg_left hs_u hb₀_pos.le
      _ = s * (1 - δ) := by dsimp [b₀, radBase]; ring
  have hsv_norm : ‖s⁻¹ • v‖ ≤ 1 - δ := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hs_pos.le), inv_mul_le_iff₀ hs_pos]
    calc ‖v‖ ≤ b₀ * radScale G v := norm_le_radBase_mul_radScale hG1 v
      _ ≤ b₀ * s := mul_le_mul_of_nonneg_left hs_v hb₀_pos.le
      _ = s * (1 - δ) := by dsimp [b₀, radBase]; ring
  have hlip_s := convex_lipschitz_on_shrunkBall hf.2.1 (fun z hz => hf.2.2 z hz) hδ hsu_norm hsv_norm
  have hdist_s : ‖s⁻¹ • u - s⁻¹ • v‖ = s⁻¹ * ‖u - v‖ := by
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hs_pos.le)]
  have hA : radExt f G u ≤ s * f (s⁻¹ • u) + 2 * (s - 1) / δ :=
    radExt_le_perspective hf hG0 hG1 u hs_u
  have hB : s * f (s⁻¹ • u) - s * f (s⁻¹ • v) ≤ (1 / δ) * ‖u - v‖ := by
    have h1 : f (s⁻¹ • u) - f (s⁻¹ • v) ≤ (1 / δ) * (s⁻¹ * ‖u - v‖) := by
      rw [← hdist_s]; exact le_trans (le_abs_self _) hlip_s
    have h2 := mul_le_mul_of_nonneg_left h1 hs_pos.le
    have h3 : s * (1 / δ * (s⁻¹ * ‖u - v‖)) = (1 / δ) * ‖u - v‖ := by field_simp [hs_pos.ne']
    linarith
  have hC : s * f (s⁻¹ • v) + 2 * (s - 1) / δ - radExt f G v ≤ (4 / δ) * (s - radScale G v) := by
    -- Compare at `s` vs `r(v)` using Lipschitzness on `b₀ B` and `f ≤ 1`.
    set rv := radScale G v
    have hrv_pos : 0 < rv := radScale_pos G v
    have hrv_norm : ‖rv⁻¹ • v‖ ≤ 1 - δ := norm_radProj_le hG1 v
    have hlip_rv := convex_lipschitz_on_shrunkBall hf.2.1 (fun z hz => hf.2.2 z hz) hδ hsv_norm hrv_norm
    have hdist_rv : ‖s⁻¹ • v - rv⁻¹ • v‖ ≤ (s - rv) / s := by
      rw [← sub_smul, norm_smul, Real.norm_eq_abs, abs_sub_comm,
        abs_of_nonneg (by linarith [inv_anti₀ hrv_pos hs_v])]
      have hv_le : ‖v‖ ≤ rv := by
        calc ‖v‖ ≤ b₀ * rv := norm_le_radBase_mul_radScale hG1 v
          _ ≤ 1 * rv := mul_le_mul_of_nonneg_right (radBase_lt_one hG0).le hrv_pos.le
          _ = rv := one_mul rv
      calc (rv⁻¹ - s⁻¹) * ‖v‖ ≤ (rv⁻¹ - s⁻¹) * rv :=
            mul_le_mul_of_nonneg_left hv_le (by linarith [inv_anti₀ hrv_pos hs_v])
        _ = (s - rv) / s := by field_simp [hrv_pos.ne', hs_pos.ne']
    have hf_le1 : f (rv⁻¹ • v) ≤ 1 := (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 v)).2
    have hdiff_s : s * (f (s⁻¹ • v) - f (rv⁻¹ • v)) ≤ (s - rv) / δ := by
      have h1 : f (s⁻¹ • v) - f (rv⁻¹ • v) ≤ (1 / δ) * ((s - rv) / s) :=
        le_trans (le_trans (le_abs_self _) hlip_rv) (mul_le_mul_of_nonneg_left hdist_rv (by positivity))
      have h2 := mul_le_mul_of_nonneg_left h1 hs_pos.le
      have h3 : s * (1 / δ * ((s - rv) / s)) = (s - rv) / δ := by field_simp [hs_pos.ne']
      linarith
    have hrem : (s - rv) * f (rv⁻¹ • v) ≤ s - rv := mul_le_of_le_one_right (by linarith) hf_le1
    have h1_le : s - rv ≤ (s - rv) / δ := by
      have : 1 ≤ 1 / δ := (one_le_div hδ).mpr hδ1.le
      have := mul_le_mul_of_nonneg_left this (by linarith : 0 ≤ s - rv)
      linarith [show (s - rv) * (1 / δ) = (s - rv) / δ by ring]
    unfold radExt radPenalty radProj
    change s * f (s⁻¹ • v) + 2 * (s - 1) / δ - (rv * f (rv⁻¹ • v) + 2 * (rv - 1) / δ) ≤
      (4 / δ) * (s - rv)
    have hpen : 2 * (s - 1) / δ - 2 * (rv - 1) / δ = 2 * ((s - rv) / δ) := by ring
    have h4 : (4 / δ) * (s - rv) = 4 * ((s - rv) / δ) := by ring
    linarith
  have hs_sub : s - radScale G v ≤ 2 * ‖u - v‖ := by
    have h1 : s - radScale G v ≤ |radScale G u - radScale G v| := by
      dsimp [s]; rcases max_cases (radScale G u) (radScale G v) with ⟨h, _⟩ | ⟨h, _⟩
      · rw [h]; exact le_abs_self _
      · rw [h, sub_self]; exact abs_nonneg _
    have h2 : (b₀)⁻¹ ≤ 2 := by
      have := inv_anti₀ (by norm_num : (0 : ℝ) < 1 / 2) hb₀
      norm_num at this; exact this
    calc s - radScale G v ≤ |radScale G u - radScale G v| := h1
      _ ≤ b₀⁻¹ * ‖u - v‖ := radScale_lipschitz hG1 u v
      _ ≤ 2 * ‖u - v‖ := mul_le_mul_of_nonneg_right h2 (norm_nonneg _)
  have hC2 : (4 / δ) * (s - radScale G v) ≤ (8 / δ) * ‖u - v‖ := by
    have := mul_le_mul_of_nonneg_left hs_sub (div_nonneg (by norm_num : (0 : ℝ) ≤ 4) hδ.le)
    linarith [show 4 / δ * (2 * ‖u - v‖) = 8 / δ * ‖u - v‖ by ring]
  have hnorm_nn : 0 ≤ ‖u - v‖ / δ := div_nonneg (norm_nonneg _) hδ.le
  linarith [show (1 / δ) * ‖u - v‖ + (8 / δ) * ‖u - v‖ = 9 * (‖u - v‖ / δ) by ring,
    show (10 / δ) * ‖u - v‖ = 10 * (‖u - v‖ / δ) by ring]

lemma continuous_radExt {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) : Continuous (radExt f G) := by
  rw [Metric.continuous_iff]
  intro x ε hε
  have hL : 0 < 10 / radDelta G := div_pos (by norm_num) (radDelta_pos hG0)
  refine ⟨ε / (10 / radDelta G), div_pos hε hL, fun y hy => ?_⟩
  rw [Real.dist_eq]; rw [dist_eq_norm] at hy
  calc |radExt f G y - radExt f G x|
      ≤ (10 / radDelta G) * ‖y - x‖ := radExt_lipschitz hf hG0 hG1 y x
    _ < (10 / radDelta G) * (ε / (10 / radDelta G)) := mul_lt_mul_of_pos_left hy hL
    _ = ε := mul_div_cancel₀ ε hL.ne'

/-- Shrunk minimum `f₀` satisfies `0 ≤ f₀ - f_* ≤ δ` and is attained on `b₀ B`. -/
lemma radMin_bounds {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) :
    0 ≤ radMin f G ∧
    (⨅ x : UnitBall d, f x.1) ≤ radMin f G ∧
    radMin f G ≤ (⨅ x : UnitBall d, f x.1) + radDelta G := by
  have hb₀_pos : 0 < radBase G := radBase_pos hG1
  have hb₀_lt1 : radBase G < 1 := radBase_lt_one hG0
  have hne_b : Nonempty (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G)) :=
    ⟨⟨0, by simp [hb₀_pos.le]⟩⟩
  have hne_B : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
  have hbdd_B : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hbdd_b : BddBelow (Set.range fun x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G) => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 (mem_unitBall_iff.mpr
      (le_trans (mem_closedBall_zero_iff.mp x.2) hb₀_lt1.le))).1⟩
  refine ⟨le_ciInf fun x => (hf.2.2 x.1 (mem_unitBall_iff.mpr
      (le_trans (mem_closedBall_zero_iff.mp x.2) hb₀_lt1.le))).1,
    le_ciInf fun x => ciInf_le hbdd_B ⟨x.1, mem_unitBall_iff.mpr
      (le_trans (mem_closedBall_zero_iff.mp x.2) hb₀_lt1.le)⟩, ?_⟩
  have hle : radMin f G - radDelta G ≤ ⨅ x : UnitBall d, f x.1 := by
    refine le_ciInf fun x => ?_
    have hmem : (radBase G) • x.1 ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G) := by
      rw [Metric.mem_closedBall, dist_zero_right, norm_smul, Real.norm_of_nonneg hb₀_pos.le]
      exact mul_le_of_le_one_right hb₀_pos.le (mem_unitBall_iff.mp x.2)
    have h1 : radMin f G ≤ f ((radBase G) • x.1) := ciInf_le hbdd_b ⟨_, hmem⟩
    have h2 : f ((1 - radDelta G) • x.1) ≤ f x.1 + radDelta G * 1 :=
      convex_contraction_le hf.2.1 (fun y hy => hf.2.2 y hy) x.2 (radDelta_pos hG0).le
        (by linarith [radDelta_le_half hG1])
    have : radBase G = 1 - radDelta G := rfl
    rw [this] at h1
    linarith
  linarith

lemma radMin_attained {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) :
    ∃ x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G), f x₀ = radMin f G := by
  have hb₀_pos : 0 < radBase G := radBase_pos hG1
  have hb₀_lt1 : radBase G < 1 := radBase_lt_one hG0
  have hcomp : IsCompact (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G)) :=
    isCompact_closedBall 0 (radBase G)
  have hne : (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G)).Nonempty :=
    ⟨0, by simp [hb₀_pos.le]⟩
  have hcont : ContinuousOn f (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G)) := by
    have hopen := convex_continuousOn_openBall hf.2.1 (fun y hy => hf.2.2 y hy)
    exact hopen.mono (Metric.closedBall_subset_ball hb₀_lt1)
  obtain ⟨x₀, hx₀, hmin⟩ := hcomp.exists_isMinOn hne hcont
  have hne_sub : Nonempty (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G)) :=
    ⟨⟨0, by simp [hb₀_pos.le]⟩⟩
  refine ⟨x₀, hx₀, le_antisymm ?_ ?_⟩
  · refine le_ciInf fun y => hmin y.2
  · have hbdd_b : BddBelow (Set.range fun x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G) => f x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 (mem_unitBall_iff.mpr
        (le_trans (mem_closedBall_zero_iff.mp x.2) hb₀_lt1.le))).1⟩
    exact ciInf_le hbdd_b ⟨x₀, hx₀⟩

lemma radMin_add_penalty_le_radExt {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    radMin f G + radPenalty G x ≤ radExt f G x := by
  have hb₀_lt1 : radBase G < 1 := radBase_lt_one hG0
  have hbdd_b : BddBelow (Set.range fun y : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase G) => f y.1) :=
    ⟨0, by rintro _ ⟨y, rfl⟩; exact (hf.2.2 y.1 (mem_unitBall_iff.mpr
      (le_trans (mem_closedBall_zero_iff.mp y.2) hb₀_lt1.le))).1⟩
  have h1 : radMin f G ≤ f (radProj G x) := ciInf_le hbdd_b ⟨radProj G x, radProj_mem_shrunkBall hG1 x⟩
  have h2 : 0 ≤ f (radProj G x) := (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 x)).1
  have h3 : 1 ≤ radScale G x := one_le_radScale G x
  unfold radExt
  nlinarith

lemma f_radProj_le_radExt {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    f (radProj G x) ≤ radExt f G x := by
  have h1 : 0 ≤ f (radProj G x) := (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 x)).1
  have h2 : 1 ≤ radScale G x := one_le_radScale G x
  have h3 : 0 ≤ radPenalty G x := radPenalty_nonneg hG0 x
  unfold radExt
  nlinarith

lemma radMin_le_radExt {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x : EuclideanSpace ℝ (Fin d)) :
    radMin f G ≤ radExt f G x := by
  linarith [radMin_add_penalty_le_radExt hf hG0 hG1 x, radPenalty_nonneg hG0 x]

lemma norm_le_two_of_radPenalty_le {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1)
    {x : EuclideanSpace ℝ (Fin d)} (hP : radPenalty G x ≤ 10) :
    ‖x‖ ≤ 2 := by
  have hδ := radDelta_pos hG0
  unfold radPenalty at hP
  have h1 : 2 * (radScale G x - 1) ≤ 10 * radDelta G := (div_le_iff₀ hδ).mp hP
  have h2 : radScale G x ≤ 2 := by unfold radDelta at h1; linarith
  have h3 := norm_le_radBase_mul_radScale hG1 x
  have h4 : radBase G ≤ 1 := (radBase_lt_one hG0).le
  nlinarith [radScale_pos G x]

end RadialExtensionDefs

end ML2BCO
