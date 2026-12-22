module

public import ML2BCOLean.CutoffFunction
public import ML2BCOLean.OUTransport

/-!
# Section 7.1b Part 2: Cutoff Gradient Estimator and Kim–Milman Gaussian Coupling

Formalizes `main.tex` lines 1440–1472 (`eq:read` and `eq:coupling`):
1. `f`-independent gradient estimator `gradEstKernel P` built via `HaltingKernel.comp`:
   - `majKernel P = iterKernel (majStepKernel P) (majM0 P)`: `m_0` i.i.d. plays when `P_σ(z) ≤ 8`
     (0 active plays when `P_σ(z) > 8`), yielding an exact `Binomial(m_0, q)` count whose strict
     majority bit `I` has probability `majPoly (majHalf P) q ≈ blendW0 P (F - B_c)`.
   - `signStepKernel P`: 1 fresh independent play (`0` when `P_σ(z) > 8`, `radProj (X(W))` when
     `P_σ(z) ≤ 8`) producing `(D_z, I, v)`.
2. Analysis-only deterministic measurable coupling `coupledGauss P f a I v` using
   `ouTransportMap (gradSignDensity P f a) v` when `P_σ(z) ≤ 8 ∧ I = true` and `v` otherwise.
3. **Master Theorem `gradEstKernel_spec`**:
   - Exact standard normal law `map Z₀ = stdGauss d`,
   - Dimension-free pointwise coupling bound `‖D_z - ∇ H_1(z) - B_g • Z₀‖ ≤ 3 B_g` (`eq:coupling`),
   - Exponentially tiny bias `‖E[D_z] - ∇ H_1(z)‖ ≤ exp(-L² / 32)` (`eq:read` 1),
   - Second moment `E[‖D_z‖²] ≤ 40 d B_g²` (`eq:read` 2),
   - Expected active play cost `E[activeCost] ≤ (m_0 + 1)(G H_1(z) + δ)` (`eq:read` 3).
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Basic Definitions, Truncation Ramp, and Unconditional OU Sign Density -/

section GradEstDefs

variable {d : ℕ}

private lemma abs_min_sub_min_le (c a b : ℝ) : |min c a - min c b| ≤ |a - b| := by
  simp only [min_def]
  split_ifs <;>
    first
    | rw [sub_self, abs_zero]; exact abs_nonneg _
    | exact le_rfl
    | (rw [abs_le]; constructor <;> linarith [le_abs_self (a - b), neg_le_abs (a - b)])

/-- Input bundle `(m, A, z)` for the cutoff gradient estimator. -/
abbrev GradIn (d : ℕ) :=
  EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)

/-- Output bundle `(D_z, I, v)` of the `f`-independent gradient estimator:
`D_z` is the gradient estimate, `I` is the majority bit, `v = J_0 • W` (or `W` outside `p ≤ 8`). -/
abbrev GradOut (d : ℕ) :=
  EuclideanSpace ℝ (Fin d) × Bool × EuclideanSpace ℝ (Fin d)

/-- Gradient estimator noise scale `B_g = a L^{50} / G` (`main.tex` line 1440). -/
noncomputable def gradBg (P : StageParams d) : ℝ :=
  fineA P * P.L ^ 50 / P.G

lemma gradBg_pos (P : StageParams d) : 0 < gradBg P :=
  div_pos (mul_pos (fineA_pos P) (pow_pos P.L_pos 50)) P.hG0

lemma gradBg_ge_one (P : StageParams d) : 1 ≤ gradBg P := by
  unfold gradBg
  rw [one_le_div P.hG0]
  have h1 : 1 ≤ fineA P * P.L ^ 50 := by
    have ha := fineA_ge_one P
    have hL : 1 ≤ P.L ^ 50 := one_le_pow₀ P.L_ge_one
    nlinarith
  linarith [P.hG1]

/-- Continuous 1-Lipschitz even radial truncation ramp `χ(w) = clamp_{[0,1]}(2√d L + 1 - ‖w‖)`:
equals `1` for `‖w‖ ≤ 2√d L` and `0` for `‖w‖ ≥ 2√d L + 1`. -/
noncomputable def gradChi (P : StageParams d) (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  max 0 (min 1 (2 * Real.sqrt (d : ℝ) * P.L + 1 - ‖w‖))

lemma gradChi_bounds (P : StageParams d) (w : EuclideanSpace ℝ (Fin d)) :
    0 ≤ gradChi P w ∧ gradChi P w ≤ 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

lemma gradChi_neg (P : StageParams d) (w : EuclideanSpace ℝ (Fin d)) :
    gradChi P (-w) = gradChi P w := by
  simp [gradChi]

lemma gradChi_eq_one_of_le (P : StageParams d) {w : EuclideanSpace ℝ (Fin d)}
    (hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L) : gradChi P w = 1 := by
  unfold gradChi
  rw [min_eq_left (by linarith), max_eq_right zero_le_one]

lemma gradChi_eq_zero_of_ge (P : StageParams d) {w : EuclideanSpace ℝ (Fin d)}
    (hw : 2 * Real.sqrt (d : ℝ) * P.L + 1 ≤ ‖w‖) : gradChi P w = 0 := by
  unfold gradChi
  rw [min_eq_right (by linarith), max_eq_left (by linarith)]

lemma gradChi_lipschitz (P : StageParams d) (w₁ w₂ : EuclideanSpace ℝ (Fin d)) :
    |gradChi P w₁ - gradChi P w₂| ≤ ‖w₁ - w₂‖ := by
  unfold gradChi
  set t₁ := 2 * Real.sqrt (d : ℝ) * P.L + 1 - ‖w₁‖
  set t₂ := 2 * Real.sqrt (d : ℝ) * P.L + 1 - ‖w₂‖
  have h1 : |max (0 : ℝ) (min 1 t₁) - max 0 (min 1 t₂)| ≤ |min (1 : ℝ) t₁ - min 1 t₂| := by
    rw [max_comm 0, max_comm 0]; exact abs_max_sub_max_le_abs _ _ 0
  have h2 : |min (1 : ℝ) t₁ - min 1 t₂| ≤ |t₁ - t₂| :=
    abs_min_sub_min_le 1 t₁ t₂
  have h3 : |t₁ - t₂| = |‖w₁‖ - ‖w₂‖| := by
    dsimp [t₁, t₂]; rw [show 2 * Real.sqrt (d : ℝ) * P.L + 1 - ‖w₁‖ -
      (2 * Real.sqrt (d : ℝ) * P.L + 1 - ‖w₂‖) = -(‖w₁‖ - ‖w₂‖) by ring, abs_neg]
  exact le_trans h1 (le_trans h2 (by rw [h3]; exact abs_norm_sub_norm_le w₁ w₂))

lemma continuous_gradChi (P : StageParams d) : Continuous (gradChi P) :=
  continuous_const.max (continuous_const.min (continuous_const.sub continuous_norm))

/-- Affine query point `X(m, A, z, w) = m + A(R z + σ w)` with `σ = 1 / κ`. -/
noncomputable def gradX (P : StageParams d) (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  a.1 + matApply a.2.1 (P.R • a.2.2 + fineSigma P • w)

lemma measurable_gradX_joint (P : StageParams d) :
    Measurable (fun p : GradIn d × EuclideanSpace ℝ (Fin d) => gradX P p.1 p.2) := by
  have hm : Measurable (fun p : GradIn d × EuclideanSpace ℝ (Fin d) => p.1.1) :=
    measurable_fst.comp measurable_fst
  have hA : Measurable (fun p : GradIn d × EuclideanSpace ℝ (Fin d) => p.1.2.1) :=
    measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hz : Measurable (fun p : GradIn d × EuclideanSpace ℝ (Fin d) => p.1.2.2) :=
    measurable_snd.comp (measurable_snd.comp measurable_fst)
  have hvec : Measurable (fun p : GradIn d × EuclideanSpace ℝ (Fin d) =>
      P.R • p.1.2.2 + fineSigma P • p.2) :=
    (hz.const_smul P.R).add (measurable_snd.const_smul (fineSigma P))
  exact hm.add (measurable_matApply_pair.comp (hA.prodMk hvec))

lemma continuous_gradX (P : StageParams d) (a : GradIn d) : Continuous (gradX P a) :=
  continuous_const.add ((continuous_matApply a.2.1).comp
    (continuous_const.add (continuous_const_smul (fineSigma P))))

/-- Truncated scalar read `Y = r(X) * χ(w) * 1_{b = true}` (`main.tex` line 1455). -/
noncomputable def gradY (P : StageParams d) (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) (b : Bool) : ℝ :=
  if b then radScale P.G (gradX P a w) * gradChi P w else 0

lemma measurable_gradY_joint (P : StageParams d) :
    Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool => gradY P p.1.1 p.1.2 p.2) := by
  have hval : Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool =>
      radScale P.G (gradX P p.1.1 p.1.2) * gradChi P p.1.2) :=
    (continuous_radScale.measurable.comp ((measurable_gradX_joint P).comp measurable_fst)).mul
      ((continuous_gradChi P).measurable.comp (measurable_snd.comp measurable_fst))
  exact Measurable.ite (measurable_snd (measurableSet_singleton true)) hval measurable_const

lemma gradY_nonneg (P : StageParams d) (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    0 ≤ gradY P a w b := by
  unfold gradY; split_ifs
  · exact mul_nonneg (radScale_pos P.G _).le (gradChi_bounds P w).1
  · exact le_rfl

/-- Clamped non-negative unknown loss part `min(10 L, max(0, e(X) - P(X)))`.
Identical to `r(X) f(π X)` on any `GoodFrame` with `P_σ(z) ≤ 8` and `‖w‖ ≤ 2√d L + 1`,
while remaining unconditionally bounded & globally Lipschitz for ALL `(m, A, z)`. -/
noncomputable def gradSignG (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  min (10 * P.L) (max 0 (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)))

/-- Clamped conditional sign mean `p_sign(w) ∈ [0, 1/2]` used for the OU transport density. -/
noncomputable def gradSignP (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  min (1 / 2) (max 0 (gradSignG P f a w * gradChi P w / P.L ^ 50))

/-- Relative density `q(w) = 1 + (1/2)(p_sign(w) - p_sign(-w))` of `J_0 • W` given `I = true`. -/
noncomputable def gradSignDensity (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  1 + (1 / 2 : ℝ) * (gradSignP P f a w - gradSignP P f a (-w))

/-- Explicit global Lipschitz constant of `gradSignDensity P f a` (depends only on `P` and `A`). -/
noncomputable def gradSignLip (P : StageParams d) (A : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  (10 * P.L + (14 / radDelta P.G) * matOpNorm A * fineSigma P) / P.L ^ 50

lemma gradSignP_bounds (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) :
    0 ≤ gradSignP P f a w ∧ gradSignP P f a w ≤ 1 / 2 :=
  ⟨le_min (by norm_num) (le_max_left _ _), min_le_left _ _⟩

lemma gradSignDensity_isOUDensity (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) :
    IsOUDensity (gradSignDensity P f a) (gradSignLip P a.2.1) := by
  have hG0 := P.hG0; have hG1 := P.hG1; have hδ0 := radDelta_pos hG0
  have hσ0 := fineSigma_pos P; have hL0 := P.L_pos
  have hK_nn : 0 ≤ gradSignLip P a.2.1 := by
    unfold gradSignLip; have := matOpNorm_nonneg a.2.1; positivity
  -- Global Lipschitz bound on `gradSignP`:
  have hG_bd : ∀ w, 0 ≤ gradSignG P f a w ∧ gradSignG P f a w ≤ 10 * P.L := fun w =>
    ⟨le_min (by positivity) (le_max_left _ _), min_le_left _ _⟩
  have hG_lip : ∀ w₁ w₂, |gradSignG P f a w₁ - gradSignG P f a w₂| ≤
      ((14 / radDelta P.G) * matOpNorm a.2.1 * fineSigma P) * ‖w₁ - w₂‖ := fun w₁ w₂ => by
    unfold gradSignG
    set u₁ := radExt f P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₁)
    set u₂ := radExt f P.G (gradX P a w₂) - radPenalty P.G (gradX P a w₂)
    have h1 : |min (10 * P.L) (max 0 u₁) - min (10 * P.L) (max 0 u₂)| ≤ |max (0 : ℝ) u₁ - max 0 u₂| :=
      abs_min_sub_min_le (10 * P.L) (max 0 u₁) (max 0 u₂)
    have h2 : |max (0 : ℝ) u₁ - max 0 u₂| ≤ |u₁ - u₂| := by
      rw [max_comm (0 : ℝ), max_comm (0 : ℝ)]; exact abs_max_sub_max_le_abs _ _ _
    have hX_diff : ‖gradX P a w₁ - gradX P a w₂‖ ≤ matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖ := by
      unfold gradX
      rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
      calc ‖matApply a.2.1 (fineSigma P • (w₁ - w₂))‖ ≤ matOpNorm a.2.1 * ‖fineSigma P • (w₁ - w₂)‖ :=
            norm_matApply_le a.2.1 _
        _ = matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖ := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0]; ring
    have he := radExt_lipschitz hf hG0 hG1 (gradX P a w₁) (gradX P a w₂)
    have hp : |radPenalty P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₂)| ≤
        (4 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := by
      have hp0 := radPenalty_lipschitz hG0 hG1 (gradX P a w₁) (gradX P a w₂)
      have hb : (1 / 2 : ℝ) ≤ radBase P.G := radBase_ge_half hG1
      have hle : 2 / (radBase P.G * radDelta P.G) ≤ 4 / radDelta P.G := by
        rw [div_le_div_iff₀ (by positivity) hδ0]; nlinarith
      exact le_trans hp0 (mul_le_mul_of_nonneg_right hle (norm_nonneg _))
    have hu : |u₁ - u₂| ≤ (14 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := by
      have hsp : u₁ - u₂ = (radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)) -
          (radPenalty P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₂)) := by dsimp [u₁, u₂]; ring
      rw [hsp]
      have htri := abs_sub (radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂))
        (radPenalty P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₂))
      linarith only [htri, he, hp, show (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ +
        (4 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ =
        (14 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ by ring]
    calc |min (10 * P.L) (max 0 u₁) - min (10 * P.L) (max 0 u₂)|
        ≤ (14 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := le_trans h1 (le_trans h2 hu)
      _ ≤ (14 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖) :=
            mul_le_mul_of_nonneg_left hX_diff (by positivity)
      _ = ((14 / radDelta P.G) * matOpNorm a.2.1 * fineSigma P) * ‖w₁ - w₂‖ := by ring
  have hP_lip : ∀ w₁ w₂, |gradSignP P f a w₁ - gradSignP P f a w₂| ≤ gradSignLip P a.2.1 * ‖w₁ - w₂‖ := fun w₁ w₂ => by
    unfold gradSignP
    set v₁ := gradSignG P f a w₁ * gradChi P w₁ / P.L ^ 50
    set v₂ := gradSignG P f a w₂ * gradChi P w₂ / P.L ^ 50
    have h1 : |min (1 / 2 : ℝ) (max 0 v₁) - min (1 / 2) (max 0 v₂)| ≤ |v₁ - v₂| := by
      have ha : |min (1 / 2 : ℝ) (max 0 v₁) - min (1 / 2) (max 0 v₂)| ≤ |max (0 : ℝ) v₁ - max 0 v₂| :=
        abs_min_sub_min_le (1 / 2 : ℝ) (max 0 v₁) (max 0 v₂)
      have hb : |max (0 : ℝ) v₁ - max 0 v₂| ≤ |v₁ - v₂| := by
        rw [max_comm (0 : ℝ), max_comm (0 : ℝ)]; exact abs_max_sub_max_le_abs _ _ _
      exact le_trans ha hb
    have hprod : |gradSignG P f a w₁ * gradChi P w₁ - gradSignG P f a w₂ * gradChi P w₂| ≤
        (10 * P.L + (14 / radDelta P.G) * matOpNorm a.2.1 * fineSigma P) * ‖w₁ - w₂‖ := by
      have hsp : gradSignG P f a w₁ * gradChi P w₁ - gradSignG P f a w₂ * gradChi P w₂ =
          gradSignG P f a w₁ * (gradChi P w₁ - gradChi P w₂) +
          (gradSignG P f a w₁ - gradSignG P f a w₂) * gradChi P w₂ := by ring
      rw [hsp]
      have htri := abs_add_le (gradSignG P f a w₁ * (gradChi P w₁ - gradChi P w₂))
        ((gradSignG P f a w₁ - gradSignG P f a w₂) * gradChi P w₂)
      have ha : |gradSignG P f a w₁ * (gradChi P w₁ - gradChi P w₂)| ≤ 10 * P.L * ‖w₁ - w₂‖ := by
        rw [abs_mul, abs_of_nonneg (hG_bd w₁).1]
        exact mul_le_mul (hG_bd w₁).2 (gradChi_lipschitz P w₁ w₂) (abs_nonneg _) (by positivity)
      have hb : |(gradSignG P f a w₁ - gradSignG P f a w₂) * gradChi P w₂| ≤
          ((14 / radDelta P.G) * matOpNorm a.2.1 * fineSigma P) * ‖w₁ - w₂‖ := by
        rw [abs_mul, abs_of_nonneg (gradChi_bounds P w₂).1]
        calc _ ≤ |gradSignG P f a w₁ - gradSignG P f a w₂| * 1 :=
              mul_le_mul_of_nonneg_left (gradChi_bounds P w₂).2 (abs_nonneg _)
          _ = |gradSignG P f a w₁ - gradSignG P f a w₂| := mul_one _
          _ ≤ _ := hG_lip w₁ w₂
      linarith only [htri, ha, hb]
    have hv : |v₁ - v₂| = |gradSignG P f a w₁ * gradChi P w₁ - gradSignG P f a w₂ * gradChi P w₂| / P.L ^ 50 := by
      dsimp [v₁, v₂]; rw [← sub_div, abs_div, abs_of_pos (pow_pos hL0 50)]
    refine le_trans h1 ?_
    rw [hv]; unfold gradSignLip
    calc _ ≤ ((10 * P.L + (14 / radDelta P.G) * matOpNorm a.2.1 * fineSigma P) * ‖w₁ - w₂‖) / P.L ^ 50 :=
          div_le_div_of_nonneg_right hprod (pow_pos hL0 50).le
      _ = _ := by ring
  -- Now verify all four fields of `IsOUDensity`:
  refine ⟨hK_nn, fun w => ?_, ?_, fun w₁ w₂ => ?_⟩
  · unfold gradSignDensity
    have h1 := gradSignP_bounds P f a w
    have h2 := gradSignP_bounds P f a (-w)
    constructor <;> linarith
  · unfold gradSignDensity
    have hP_cont : Continuous (gradSignP P f a) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / (gradSignLip P a.2.1 + 1), by positivity, fun y hy => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hy
      calc |gradSignP P f a y - gradSignP P f a x| ≤ gradSignLip P a.2.1 * ‖y - x‖ := hP_lip y x
        _ ≤ (gradSignLip P a.2.1 + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
        _ < (gradSignLip P a.2.1 + 1) * (ε / (gradSignLip P a.2.1 + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
        _ = ε := mul_div_cancel₀ ε (by positivity)
    have hint_p : Integrable (gradSignP P f a) (stdGauss d) :=
      Integrable.mono' (integrable_const (1 / 2 : ℝ)) hP_cont.aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (gradSignP_bounds P f a w).1]; exact (gradSignP_bounds P f a w).2)
    have hint_m : Integrable (fun w => gradSignP P f a (-w)) (stdGauss d) :=
      Integrable.mono' (integrable_const (1 / 2 : ℝ)) (hP_cont.comp continuous_neg).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (gradSignP_bounds P f a (-w)).1]; exact (gradSignP_bounds P f a (-w)).2)
    have hsym : ∫ w, gradSignP P f a (-w) ∂stdGauss d = ∫ w, gradSignP P f a w ∂stdGauss d := by
      let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
      have hmap := MeasureTheory.integral_map (μ := stdGauss d)
        eNeg.continuous.measurable.aemeasurable
        (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact hint_p.aestronglyMeasurable) (f := gradSignP P f a)
      rw [stdGauss_map_linearIsometryEquiv eNeg] at hmap
      exact hmap.symm
    have hint_sub : Integrable (fun w => gradSignP P f a w - gradSignP P f a (-w)) (stdGauss d) :=
      hint_p.sub hint_m
    change ∫ w, ((1 : ℝ) + (1 / 2 : ℝ) * (gradSignP P f a w - gradSignP P f a (-w))) ∂stdGauss d = 1
    rw [integral_add (integrable_const (1 : ℝ)) (hint_sub.const_mul (1 / 2 : ℝ)),
      integral_const, probReal_univ, one_smul, integral_const_mul, integral_sub hint_p hint_m, hsym]
    ring
  · unfold gradSignDensity
    have hsp : (1 + (1 / 2 : ℝ) * (gradSignP P f a w₁ - gradSignP P f a (-w₁))) -
        (1 + (1 / 2 : ℝ) * (gradSignP P f a w₂ - gradSignP P f a (-w₂))) =
        (1 / 2 : ℝ) * ((gradSignP P f a w₁ - gradSignP P f a w₂) -
          (gradSignP P f a (-w₁) - gradSignP P f a (-w₂))) := by ring
    rw [hsp, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    have htri := abs_sub (gradSignP P f a w₁ - gradSignP P f a w₂)
      (gradSignP P f a (-w₁) - gradSignP P f a (-w₂))
    have hneg : ‖-w₁ - -w₂‖ = ‖w₁ - w₂‖ := by rw [show -w₁ - -w₂ = -(w₁ - w₂) by abel, norm_neg]
    have h1 := hP_lip w₁ w₂
    have h2 := hP_lip (-w₁) (-w₂)
    rw [hneg] at h2
    linarith only [htri, h1, h2]

/-- Analysis-only deterministic measurable Gaussian coupling map `Z₀ = coupledGauss P f a I v`.
Uses Kim–Milman reverse OU transport `ouTransportMap (gradSignDensity P f a)` when `P_σ(z) ≤ 8 ∧ I = true`,
and the identity otherwise. -/
noncomputable def coupledGauss (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) (I : Bool) (v : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 ∧ I = true then
    ouTransportMap (gradSignDensity P f a) v
  else v

private lemma measurable_gradSignP_joint (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) :
    Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradSignP P f q.1 q.2) := by
  have hX_pos : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradX P q.1 q.2) :=
    measurable_gradX_joint P
  have hd : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) =>
      radExt f P.G (gradX P q.1 q.2) - radPenalty P.G (gradX P q.1 q.2)) :=
    ((continuous_radExt hf P.hG0 P.hG1).measurable.comp hX_pos).sub
      (continuous_radPenalty.measurable.comp hX_pos)
  have hG : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradSignG P f q.1 q.2) := by
    unfold gradSignG
    exact (measurable_const (a := 10 * P.L)).min ((measurable_const (a := (0 : ℝ))).max hd)
  unfold gradSignP
  exact (measurable_const (a := (1 / 2 : ℝ))).min ((measurable_const (a := (0 : ℝ))).max
    ((hG.mul ((continuous_gradChi P).measurable.comp measurable_snd)).div_const (P.L ^ 50)))

private lemma meas_sub {α : Type*} [MeasurableSpace α] {f g : α → ℝ}
    (hf : Measurable f) (hg : Measurable g) : Measurable (fun x => f x - g x) := hf.sub hg

private lemma meas_ite {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {p : α → Prop} [DecidablePred p] {f g : α → β}
    (hp : MeasurableSet {x | p x}) (hf : Measurable f) (hg : Measurable g) :
    Measurable (fun x => if p x then f x else g x) := Measurable.ite hp hf hg

private lemma meas_comp_eq {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {g : β → γ} {f : α → β} {h : α → γ} (hg : Measurable g) (hf : Measurable f)
    (heq : ∀ x, h x = g (f x)) : Measurable h :=
  (show h = g ∘ f from funext heq) ▸ hg.comp hf

private lemma meas_smul {α : Type*} [MeasurableSpace α] {d : ℕ}
    {c : α → ℝ} {v : α → EuclideanSpace ℝ (Fin d)} (hc : Measurable c) (hv : Measurable v) :
    Measurable (fun x => c x • v x) := hc.smul hv

private lemma measurable_gradSignDensity_joint (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) :
    Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradSignDensity P f q.1 q.2) := by
  have hP_pos := measurable_gradSignP_joint P hf
  have hneg : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => (q.1, -q.2)) :=
    measurable_fst.prodMk (continuous_neg.measurable.comp measurable_snd)
  have hP_neg : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradSignP P f q.1 (-q.2)) :=
    meas_comp_eq hP_pos hneg (fun _ => rfl)
  rw [show (fun q : GradIn d × EuclideanSpace ℝ (Fin d) => gradSignDensity P f q.1 q.2) =
    fun q => 1 + (1 / 2 : ℝ) * (gradSignP P f q.1 q.2 - gradSignP P f q.1 (-q.2)) from funext fun _ => rfl]
  exact ((meas_sub hP_pos hP_neg).const_mul (1 / 2 : ℝ)).const_add 1

private lemma measurable_coupledGauss_fixed (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) (I : Bool) :
    Measurable (coupledGauss P f a I) := by
  unfold coupledGauss
  by_cases h : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 ∧ I = true
  · simp only [h]
    exact measurable_ouTransportMap (gradSignDensity_isOUDensity P hf a)
  · simp only [h, ↓reduceIte]
    exact measurable_id

private lemma measurable_coupledGauss_at (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) :
    Measurable (fun y : GradOut d => coupledGauss P f a y.2.1 y.2.2) := by
  have hsplit : (fun y : GradOut d => coupledGauss P f a y.2.1 y.2.2) =
      fun y => if y.2.1 = true then coupledGauss P f a true y.2.2 else coupledGauss P f a false y.2.2 :=
    funext fun y => by cases y.2.1 <;> simp
  rw [hsplit]
  exact meas_ite ((measurable_fst.comp measurable_snd) (measurableSet_singleton true))
    (meas_comp_eq (measurable_coupledGauss_fixed P hf a true) (measurable_snd.comp measurable_snd) (fun _ => rfl))
    (meas_comp_eq (measurable_coupledGauss_fixed P hf a false) (measurable_snd.comp measurable_snd) (fun _ => rfl))

lemma measurable_coupledGauss_joint (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) :
    Measurable (fun p : (GradIn d × Bool) × EuclideanSpace ℝ (Fin d) =>
      coupledGauss P f p.1.1 p.1.2 p.2) := by
  have hou : Measurable (fun q : GradIn d × EuclideanSpace ℝ (Fin d) =>
      ouTransportMap (gradSignDensity P f q.1) q.2) :=
    measurable_ouTransportMap_joint (Θ := GradIn d) (gradSignDensity P f) (fun a => gradSignLip P a.2.1)
      (measurable_gradSignDensity_joint P hf) (fun a => gradSignDensity_isOUDensity P hf a)
  have hou2 : Measurable (fun p : (GradIn d × Bool) × EuclideanSpace ℝ (Fin d) =>
      ouTransportMap (gradSignDensity P f p.1.1) p.2) :=
    meas_comp_eq hou ((measurable_fst.comp measurable_fst).prodMk measurable_snd) (fun _ => rfl)
  have hcond : MeasurableSet {p : (GradIn d × Bool) × EuclideanSpace ℝ (Fin d) |
      scaledP P p.1.1.1 p.1.1.2.1 (fineSigma P) p.1.1.2.2 ≤ 8 ∧ p.1.2 = true} :=
    ((meas_comp_eq (measurable_scaledP_joint P (fineSigma P)) (measurable_fst.comp measurable_fst) (fun _ => rfl)) measurableSet_Iic).inter
      ((measurable_snd.comp measurable_fst) (measurableSet_singleton true))
  rw [show (fun p : (GradIn d × Bool) × EuclideanSpace ℝ (Fin d) => coupledGauss P f p.1.1 p.1.2 p.2) =
    fun p => if scaledP P p.1.1.1 p.1.1.2.1 (fineSigma P) p.1.1.2.2 ≤ 8 ∧ p.1.2 = true then
      ouTransportMap (gradSignDensity P f p.1.1) p.2 else p.2 from funext fun _ => rfl]
  exact meas_ite hcond hou2 measurable_snd

end GradEstDefs

/-! ### Part 2: Pointwise Bounds on `gradY`, `gradSignP`, and Gaussian Tail Integrals -/

section GradEstEstimates

variable {d : ℕ}

/-- On `‖A‖ ≤ 2 / √d`, `P_σ(z) ≤ 8`, `L ≥ 20`:
1. `0 ≤ gradY P a w b ≤ 10 L` everywhere,
2. `gradSignP P f a w = (radExt - radPenalty) * gradChi / L^50` everywhere (clamps inactive!). -/
lemma gradY_and_signP_exact (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ))
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) :
    (∀ w, radScale P.G (gradX P a w) * gradChi P w ≤ 10 * P.L) ∧
    (∀ w b, 0 ≤ gradY P a w b ∧ gradY P a w b ≤ 10 * P.L) ∧
    (∀ w, gradSignP P f a w =
      (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w / P.L ^ 50) := by
  have hG0 := P.hG0; have hG1 := P.hG1; have hσ0 := fineSigma_pos P
  have hcent2 := norm_center_le_two_of_scaledP_le_eight P a.1 a.2.1 (fineSigma P) a.2.2 hp8
  have hd1 : (1 : ℝ) ≤ Real.sqrt (d : ℝ) := by
    rw [Real.le_sqrt (by norm_num) (Nat.cast_nonneg _)]; norm_num; exact P.hd
  have hσ_le : fineSigma P ≤ 1 / 1000 := by
    unfold fineSigma
    exact one_div_le_one_div_of_le (by norm_num) P.κ_ge_1000
  have hrad_on_supp : ∀ w, ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L + 1 →
      radScale P.G (gradX P a w) ≤ 10 * P.L := fun w hw => by
    have hAw : ‖matApply a.2.1 (fineSigma P • w)‖ ≤ P.L := by
      calc ‖matApply a.2.1 (fineSigma P • w)‖
          ≤ matOpNorm a.2.1 * (fineSigma P * ‖w‖) := by
            have := norm_matApply_le a.2.1 (fineSigma P • w)
            rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0] at this
        _ ≤ (2 / Real.sqrt (d : ℝ)) * ((1 / 1000) * (2 * Real.sqrt (d : ℝ) * P.L + 1)) := by
            refine mul_le_mul hA (mul_le_mul hσ_le hw (norm_nonneg w) (by norm_num)) (by positivity) (by positivity)
        _ = (4 / 1000 : ℝ) * P.L + 2 / (1000 * Real.sqrt (d : ℝ)) := by
            have hs0 : Real.sqrt (d : ℝ) ≠ 0 := by linarith
            field_simp [hs0]; ring
        _ ≤ (4 / 1000 : ℝ) * P.L + 2 / 1000 := by
            have : 2 / (1000 * Real.sqrt (d : ℝ)) ≤ 2 / 1000 :=
              div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
            linarith
        _ ≤ P.L := by linarith
    have hXn : ‖gradX P a w‖ ≤ 2 + P.L := by
      have heq : gradX P a w = (a.1 + matApply a.2.1 (P.R • a.2.2)) + matApply a.2.1 (fineSigma P • w) := by
        unfold gradX; rw [matApply_add, add_assoc]
      rw [heq]
      linarith only [norm_add_le (a.1 + matApply a.2.1 (P.R • a.2.2)) (matApply a.2.1 (fineSigma P • w)), hcent2, hAw]
    unfold radScale
    refine max_le (by linarith) ?_
    have hb := radBase_ge_half hG1
    calc ‖gradX P a w‖ / radBase P.G ≤ (2 + P.L) / (1 / 2) :=
          div_le_div₀ (by positivity) hXn (by norm_num) hb
      _ = 4 + 2 * P.L := by ring
      _ ≤ 10 * P.L := by linarith
  have hmul_le : ∀ w, radScale P.G (gradX P a w) * gradChi P w ≤ 10 * P.L := fun w => by
    by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L + 1
    · calc radScale P.G (gradX P a w) * gradChi P w ≤ radScale P.G (gradX P a w) * 1 :=
            mul_le_mul_of_nonneg_left (gradChi_bounds P w).2 (radScale_pos P.G _).le
        _ = radScale P.G (gradX P a w) := mul_one _
        _ ≤ 10 * P.L := hrad_on_supp w hw
    · push Not at hw
      rw [gradChi_eq_zero_of_ge P hw.le, mul_zero]; positivity
  have hY_bd : ∀ w b, 0 ≤ gradY P a w b ∧ gradY P a w b ≤ 10 * P.L := fun w b => by
    refine ⟨gradY_nonneg P a w b, ?_⟩
    unfold gradY; split_ifs
    · exact hmul_le w
    · positivity
  have hP_eq : ∀ w, gradSignP P f a w =
      (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w / P.L ^ 50 := fun w => by
    have hdiff_eq : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) =
        radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) := by
      unfold radExt; ring
    have hfb := hf.2.2 (radProj P.G (gradX P a w)) (radProj_mem_unitBall hG0 hG1 _)
    have hdiff_nn : 0 ≤ radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) := by
      rw [hdiff_eq]; exact mul_nonneg (radScale_pos P.G _).le hfb.1
    have hdiff_le_rad : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) ≤ radScale P.G (gradX P a w) := by
      rw [hdiff_eq]
      exact mul_le_of_le_one_right (radScale_pos P.G _).le hfb.2
    have hprod_eq : gradSignG P f a w * gradChi P w =
        (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w := by
      by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L + 1
      · unfold gradSignG
        rw [max_eq_right hdiff_nn, min_eq_right (le_trans hdiff_le_rad (hrad_on_supp w hw))]
      · push Not at hw
        rw [gradChi_eq_zero_of_ge P hw.le, mul_zero, mul_zero]
    unfold gradSignP
    rw [hprod_eq]
    have hnn : 0 ≤ (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w / P.L ^ 50 :=
      div_nonneg (mul_nonneg hdiff_nn (gradChi_bounds P w).1) (pow_pos P.L_pos 50).le
    have hle_half : (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w / P.L ^ 50 ≤ 1 / 2 := by
      have hnum : (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w ≤ 10 * P.L :=
        le_trans (mul_le_mul_of_nonneg_right hdiff_le_rad (gradChi_bounds P w).1) (hmul_le w)
      have hL49 : (20 : ℝ) ≤ P.L ^ 49 := by
        have h1 : (20 : ℝ) ^ 1 ≤ P.L ^ 1 := by simpa using hL20
        have h2 : P.L ^ 1 ≤ P.L ^ 49 := pow_le_pow_right₀ P.L_ge_one (by omega)
        linarith
      have hden : 20 * P.L ≤ P.L ^ 50 := by
        calc 20 * P.L ≤ P.L ^ 49 * P.L := mul_le_mul_of_nonneg_right hL49 P.L_pos.le
          _ = P.L ^ 50 := by ring
      rw [div_le_iff₀ (pow_pos P.L_pos 50)]; linarith
    rw [max_eq_right hnn, min_eq_right hle_half]
  exact ⟨hmul_le, hY_bd, hP_eq⟩

/-- Exponentially small Gaussian tail integral of `(1 + ‖w‖)^2 * (1 - gradChi P w)`. -/
lemma gradTail_integral_le (P : StageParams d) (hL2 : 2 ≤ P.L) :
    ∫ w, (1 + ‖w‖) ^ 2 * (1 - gradChi P w) ∂stdGauss d ≤ 16 * Real.exp (-P.L ^ 2 / 4) := by
  have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
      (1 + ‖w‖) ^ 2 * (1 - gradChi P w) ≤
        (16 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4) := fun w => by
    by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
    · rw [gradChi_eq_one_of_le P hw, sub_self, mul_zero]; positivity
    · push Not at hw
      have h1_le : (1 + ‖w‖) ^ 2 ≤ 16 * Real.exp (‖w‖ ^ 2 / 8) := by
        have hsq : (1 + ‖w‖) ^ 2 ≤ 2 + 2 * ‖w‖ ^ 2 := by nlinarith [sq_nonneg (‖w‖ - 1)]
        have hexp : 1 + ‖w‖ ^ 2 / 8 ≤ Real.exp (‖w‖ ^ 2 / 8) := by linarith [Real.add_one_le_exp (‖w‖ ^ 2 / 8)]
        linarith
      have hchi : 1 - gradChi P w ≤ 1 := by linarith [(gradChi_bounds P w).1]
      have hnorm_sq : 4 * (d : ℝ) * P.L ^ 2 ≤ ‖w‖ ^ 2 := by
        have hsq := sq_le_sq' (by linarith [norm_nonneg w, show 0 ≤ 2 * Real.sqrt (d : ℝ) * P.L by positivity]) hw.le
        rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)] at hsq; linarith
      have hexp_split : Real.exp (‖w‖ ^ 2 / 8) ≤
          Real.exp (-(d : ℝ) * P.L ^ 2 / 2) * Real.exp (‖w‖ ^ 2 / 4) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by linarith)
      calc (1 + ‖w‖) ^ 2 * (1 - gradChi P w)
          ≤ (1 + ‖w‖) ^ 2 * 1 := mul_le_mul_of_nonneg_left hchi (sq_nonneg _)
        _ = (1 + ‖w‖) ^ 2 := mul_one _
        _ ≤ 16 * Real.exp (‖w‖ ^ 2 / 8) := h1_le
        _ ≤ 16 * (Real.exp (-(d : ℝ) * P.L ^ 2 / 2) * Real.exp (‖w‖ ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hexp_split (by norm_num)
        _ = (16 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4) := by ring
  have hint_l : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (1 + ‖w‖) ^ 2 * (1 - gradChi P w)) (stdGauss d) :=
    Integrable.mono' (integrable_pow_one_add_norm d 2)
      ((((continuous_const.add continuous_norm).pow 2).mul (continuous_const.sub (continuous_gradChi P))).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _),
          abs_of_nonneg (by linarith [(gradChi_bounds P w).2])]
        exact mul_le_of_le_one_right (sq_nonneg _) (by linarith [(gradChi_bounds P w).1]))
  have h2le : (2 : ℝ) ^ ((d : ℝ) / 2) ≤ Real.exp (d : ℝ) := by
    have hlog2 : Real.log 2 ≤ 1 := by
      have : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
      exact (Real.log_le_iff_le_exp (by norm_num)).mpr this
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact Real.exp_le_exp.mpr (by nlinarith [Nat.cast_nonneg (α := ℝ) d])
  calc ∫ w, (1 + ‖w‖) ^ 2 * (1 - gradChi P w) ∂stdGauss d
      ≤ ∫ w, (16 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4) ∂stdGauss d :=
        integral_mono hint_l ((stdGauss_integrable_exp_quarter_norm_sq d).const_mul _) hpt
    _ = (16 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * (2 : ℝ) ^ ((d : ℝ) / 2) := by
        rw [integral_const_mul, stdGauss_integral_exp_quarter_norm_sq d]
    _ ≤ (16 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (d : ℝ) :=
        mul_le_mul_of_nonneg_left h2le (by positivity)
    _ = 16 * Real.exp ((d : ℝ) - (d : ℝ) * P.L ^ 2 / 2) := by rw [mul_assoc, ← Real.exp_add]; congr 2; ring
    _ ≤ 16 * Real.exp (-P.L ^ 2 / 4) := by
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by norm_num)
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
        have hLsq : 4 ≤ P.L ^ 2 := by nlinarith
        nlinarith

/-- Joint pushforward of `(c.1 0, c.2.1 0)` under `stepCoinLaw d` is `(stdGauss d).prod unif01`. -/
lemma stepCoinLaw_map_gauss_unif_pair (d : ℕ) :
    (stepCoinLaw d).map (fun c : StepCoin d => (c.1 0, c.2.1 0)) = (stdGauss d).prod unif01 := by
  have h1 : MeasurePreserving (fun f : ℕ → EuclideanSpace ℝ (Fin d) => f 0)
      (Measure.infinitePi fun _ : ℕ => stdGauss d) (stdGauss d) :=
    _root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0
  have h2 : MeasurePreserving (fun q : (ℕ → ℝ) × EuclideanSpace ℝ (Fin d) => q.1 0)
      ((Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)) unif01 :=
    (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => unif01) 0).comp
      (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => unif01) (ν := ballCoinLaw d))
  exact (h1.prod h2).map_eq

/-- Exact integral of a bounded measurable function of `(c.1 0, c.2.1 0)` under `stepCoinLaw d`. -/
lemma integral_stepCoinLaw_gauss_unif {d : ℕ} {Φ : EuclideanSpace ℝ (Fin d) × ℝ → ℝ}
    (hΦ : Measurable Φ) :
    ∫ c, Φ (c.1 0, c.2.1 0) ∂stepCoinLaw d = ∫ p, Φ p ∂((stdGauss d).prod unif01) := by
  have hmp : Measurable (fun c : StepCoin d => (c.1 0, c.2.1 0)) :=
    ((measurable_pi_apply 0).comp measurable_fst).prodMk
      ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd))
  have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d) hmp.aemeasurable
    (by rw [stepCoinLaw_map_gauss_unif_pair d]; exact hΦ.aestronglyMeasurable)
  rw [stepCoinLaw_map_gauss_unif_pair d] at hmap
  exact hmap.symm

end GradEstEstimates

/-! ### Part 3: `f`-Independent Gradient Estimator Kernel (`majKernel`, `signStepKernel`, `gradEstKernel`) -/

section GradEstKernel

variable {d : ℕ}

/-- Clamped per-trial majority probability `p_maj(a, w, b) ∈ [0, 1]` (`main.tex` line 1460). -/
noncomputable def majProb (P : StageParams d) (a : GradIn d)
    (w : EuclideanSpace ℝ (Fin d)) (b : Bool) : ℝ :=
  max 0 (min 1 (1 / 2 + (scaledP P a.1 a.2.1 (fineSigma P) a.2.2 + gradY P a w b -
    cutoffBc P a.1 a.2.1 a.2.2) / (2 * majScale P)))

lemma majProb_bounds (P : StageParams d) (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    0 ≤ majProb P a w b ∧ majProb P a w b ≤ 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

lemma measurable_majProb_joint (P : StageParams d) :
    Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool => majProb P p.1.1 p.1.2 p.2) := by
  unfold majProb
  have hp : Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool =>
      scaledP P p.1.1.1 p.1.1.2.1 (fineSigma P) p.1.1.2.2) :=
    (measurable_scaledP_joint P (fineSigma P)).comp (measurable_fst.comp measurable_fst)
  have hBc : Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool =>
      cutoffBc P p.1.1.1 p.1.1.2.1 p.1.1.2.2) :=
    (measurable_cutoffBc_joint P).comp (measurable_fst.comp measurable_fst)
  exact measurable_const.max (measurable_const.min
    (measurable_const.add (((hp.add (measurable_gradY_joint P)).sub hBc).div_const (2 * majScale P))))

/-- Clamped per-read sign mean `p_sign(a, w, b) ∈ [0, 1/2]` (`main.tex` line 1464). -/
noncomputable def signProb (P : StageParams d) (a : GradIn d)
    (w : EuclideanSpace ℝ (Fin d)) (b : Bool) : ℝ :=
  max 0 (min (1 / 2) (gradY P a w b / P.L ^ 50))

lemma signProb_bounds (P : StageParams d) (a : GradIn d) (w : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    0 ≤ signProb P a w b ∧ signProb P a w b ≤ 1 / 2 :=
  ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

lemma measurable_signProb_joint (P : StageParams d) :
    Measurable (fun p : (GradIn d × EuclideanSpace ℝ (Fin d)) × Bool => signProb P p.1.1 p.1.2 p.2) := by
  unfold signProb
  exact measurable_const.max (measurable_const.min ((measurable_gradY_joint P).div_const (P.L ^ 50)))

lemma continuous_majProb_at (P : StageParams d) (a : GradIn d) (b : Bool) :
    Continuous (fun w : EuclideanSpace ℝ (Fin d) => majProb P a w b) := by
  have hc : Continuous (fun w : EuclideanSpace ℝ (Fin d) => gradY P a w b) := by
    unfold gradY
    cases b
    · exact continuous_const
    · exact (continuous_radScale.comp (continuous_gradX P a)).mul (continuous_gradChi P)
  unfold majProb
  exact continuous_const.max (continuous_const.min
    (continuous_const.add (((continuous_const.add hc).sub continuous_const).div_const (2 * majScale P))))

lemma continuous_signProb_at (P : StageParams d) (a : GradIn d) (b : Bool) :
    Continuous (fun w : EuclideanSpace ℝ (Fin d) => signProb P a w b) := by
  have hc : Continuous (fun w : EuclideanSpace ℝ (Fin d) => gradY P a w b) := by
    unfold gradY
    cases b
    · exact continuous_const
    · exact (continuous_radScale.comp (continuous_gradX P a)).mul (continuous_gradChi P)
  unfold signProb
  exact continuous_const.max (continuous_const.min (hc.div_const (P.L ^ 50)))

noncomputable def majStepNext (P : StageParams d)
    (s : Bool × GradIn d × ℕ) (c : StepCoin d) (b : Bool) : Bool × GradIn d × ℕ :=
  if s.1 = true then s
  else (true, s.2.1, s.2.2 + (if c.2.1 0 ≤ majProb P s.2.1 (c.1 0) b then (1 : ℕ) else 0))

lemma measurable_majStepNext (P : StageParams d) :
    Measurable (fun p : (Bool × GradIn d × ℕ) × StepCoin d × Bool =>
      majStepNext P p.1 p.2.1 p.2.2) := by
  let S := (Bool × GradIn d × ℕ) × StepCoin d × Bool
  have hdone : MeasurableSet {p : S | p.1.1 = true} :=
    (measurable_fst.comp measurable_fst) (measurableSet_singleton true)
  have hfst : Measurable (fun p : S => p.1) := measurable_fst
  have ha : Measurable (fun p : S => p.1.2.1) :=
    measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hk : Measurable (fun p : S => p.1.2.2) :=
    measurable_snd.comp (measurable_snd.comp measurable_fst)
  have hw : Measurable (fun p : S => p.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hu : Measurable (fun p : S => p.2.1.2.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_snd)))
  have hb : Measurable (fun p : S => p.2.2) := measurable_snd.comp measurable_snd
  have hmp : Measurable (fun p : S => majProb P p.1.2.1 (p.2.1.1 0) p.2.2) :=
    meas_comp_eq (measurable_majProb_joint P) ((ha.prodMk hw).prodMk hb) (fun _ => rfl)
  have hhit : Measurable (fun p : S => if p.2.1.2.1 0 ≤ majProb P p.1.2.1 (p.2.1.1 0) p.2.2 then (1 : ℕ) else 0) :=
    meas_ite (measurableSet_le hu hmp) (measurable_const (a := (1 : ℕ))) (measurable_const (a := (0 : ℕ)))
  have hcnt : Measurable (fun p : S => p.1.2.2 + (if p.2.1.2.1 0 ≤ majProb P p.1.2.1 (p.2.1.1 0) p.2.2 then (1 : ℕ) else 0)) :=
    meas_comp_eq (Measurable.of_discrete (f := fun q : ℕ × ℕ => q.1 + q.2)) (hk.prodMk hhit) (fun _ => rfl)
  have hbr : Measurable (fun p : S => (true, p.1.2.1, p.1.2.2 + (if p.2.1.2.1 0 ≤ majProb P p.1.2.1 (p.2.1.1 0) p.2.2 then (1 : ℕ) else 0))) :=
    (measurable_const (a := true)).prodMk (ha.prodMk hcnt)
  rw [show (fun p : S => majStepNext P p.1 p.2.1 p.2.2) =
    fun p => if p.1.1 = true then p.1
      else (true, p.1.2.1, p.1.2.2 + (if p.2.1.2.1 0 ≤ majProb P p.1.2.1 (p.2.1.1 0) p.2.2 then (1 : ℕ) else 0))
    from funext fun _ => rfl]
  exact meas_ite hdone hfst hbr

/-- Single majority trial kernel `majStepKernel P : HaltingKernel d 1 (GradIn d × ℕ) (GradIn d × ℕ)`.
On `scaledP > 8`, halts immediately with 0 active plays; on `scaledP ≤ 8`, executes 1 oracle play
at `radProj P.G (gradX P a (c.1 0))` and increments the count iff `c.2.1 0 ≤ majProb P a (c.1 0) b`. -/
noncomputable def majStepKernel (P : StageParams d) :
    HaltingKernel d 1 (GradIn d × ℕ) (GradIn d × ℕ) where
  State := Bool × GradIn d × ℕ
  measState := inferInstance
  sm :=
    { act := fun s c => radProj P.G (gradX P s.2.1 (c.1 0))
      act_mem := fun _ _ => radProj_mem_unitBall P.hG0 P.hG1 _
      act_meas := continuous_radProj.measurable.comp
        ((measurable_gradX_joint P).comp
          ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
            ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd))))
      next := majStepNext P
      next_meas := measurable_majStepNext P }
  init p := (decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2), p.1, p.2)
  init_meas := by
    have hgt : MeasurableSet {p : GradIn d × ℕ | 8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2} :=
      ((measurable_scaledP_joint P (fineSigma P)).comp measurable_fst) measurableSet_Ioi
    have hdec : Measurable (fun p : GradIn d × ℕ =>
        decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2)) := by
      have heq : (fun p : GradIn d × ℕ => decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2)) =
          fun p => if 8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2 then true else false := by
        funext p; by_cases h : 8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2 <;> simp [h]
      rw [heq]; exact Measurable.ite hgt (measurable_const (a := true)) (measurable_const (a := false))
    exact hdec.prodMk (measurable_fst.prodMk measurable_snd)
  isDone s := s.1
  isDone_meas := measurable_fst
  isDone_absorbing s c b hs := by unfold majStepNext; simp [hs]
  done_at_N p τ := by
    change (majStepNext P (decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2), p.1, p.2)
      (τ 0).1 (τ 0).2).1 = true
    unfold majStepNext
    by_cases h : decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2) = true <;> simp [h]
  out s := s.2
  out_meas := measurable_snd

private lemma majStepKernel_output_eq (P : StageParams d) (p : GradIn d × ℕ) (τ : Transcript d 1) :
    (majStepKernel P).output p τ =
      (majStepNext P (decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2), p.1, p.2)
        (τ 0).1 (τ 0).2).2 := rfl

private lemma majStepKernel_output_fst (P : StageParams d) (p : GradIn d × ℕ) (τ : Transcript d 1) :
    ((majStepKernel P).output p τ).1 = p.1 := by
  rw [majStepKernel_output_eq]; unfold majStepNext
  by_cases h : decide (8 < scaledP P p.1.1 p.1.2.1 (fineSigma P) p.1.2.2) = true <;> simp [h]

/-- `m_0`-trial majority voting kernel `majKernel P = iterKernel (majStepKernel P) (majM0 P)`. -/
noncomputable def majKernel (P : StageParams d) :
    HaltingKernel d (1 * majM0 P) (GradIn d × ℕ) (GradIn d × ℕ) :=
  iterKernel (majStepKernel P) (majM0 P)

noncomputable def signStepNext (P : StageParams d)
    (s : Bool × GradIn d × ℕ × GradOut d) (c : StepCoin d) (b : Bool) :
    Bool × GradIn d × ℕ × GradOut d :=
  if s.1 then s
  else if scaledP P s.2.1.1 s.2.1.2.1 (fineSigma P) s.2.1.2.2 ≤ 8 then
    let I : Bool := decide (majHalf P < s.2.2.1)
    let J : ℝ :=
      if I then (if c.2.1 0 ≤ (1 + signProb P s.2.1 (c.1 0) b) / 2 then (1 : ℝ) else -1)
      else (if c.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)
    let v := J • c.1 0
    let base := if I then scaledPGrad P s.2.1.1 s.2.1.2.1 (fineSigma P) s.2.1.2.2
                else cutoffBcGrad P s.2.1.1 s.2.1.2.1 s.2.1.2.2
    (true, s.2.1, s.2.2.1, ((P.G)⁻¹ • base + gradBg P • v, I, v))
  else
    (true, s.2.1, s.2.2.1,
      ((P.G)⁻¹ • cutoffBcGrad P s.2.1.1 s.2.1.2.1 s.2.1.2.2 + gradBg P • c.1 0, false, c.1 0))

lemma measurable_signStepNext (P : StageParams d) :
    Measurable (fun p : (Bool × GradIn d × ℕ × GradOut d) × StepCoin d × Bool =>
      signStepNext P p.1 p.2.1 p.2.2) := by
  let S := (Bool × GradIn d × ℕ × GradOut d) × StepCoin d × Bool
  have hdone : MeasurableSet {p : S | p.1.1 = true} :=
    (measurable_fst.comp measurable_fst) (measurableSet_singleton true)
  have ha : Measurable (fun p : S => p.1.2.1) :=
    measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hk : Measurable (fun p : S => p.1.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
  have hw : Measurable (fun p : S => p.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hu : Measurable (fun p : S => p.2.1.2.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_snd)))
  have hb : Measurable (fun p : S => p.2.2) := measurable_snd.comp measurable_snd
  have hp8 : MeasurableSet {p : S | scaledP P p.1.2.1.1 p.1.2.1.2.1 (fineSigma P) p.1.2.1.2.2 ≤ 8} :=
    ((measurable_scaledP_joint P (fineSigma P)).comp ha) measurableSet_Iic
  have hI : Measurable (fun p : S => decide (majHalf P < p.1.2.2.1)) :=
    (Measurable.of_discrete (f := fun k : ℕ => decide (majHalf P < k))).comp hk
  have hI_set : MeasurableSet {p : S | decide (majHalf P < p.1.2.2.1) = true} :=
    hI (measurableSet_singleton true)
  have hsp : Measurable (fun p : S => (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2) :=
    ((((measurable_signProb_joint P).comp ((ha.prodMk hw).prodMk hb)).const_add 1).div_const 2)
  have hJ : Measurable (fun p : S =>
      if decide (majHalf P < p.1.2.2.1) then
        (if p.2.1.2.1 0 ≤ (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2 then (1 : ℝ) else -1)
      else (if p.2.1.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)) :=
    Measurable.ite hI_set
      (Measurable.ite (measurableSet_le hu hsp) (measurable_const (a := (1 : ℝ))) (measurable_const (a := (-1 : ℝ))))
      (Measurable.ite (measurableSet_le hu (measurable_const (a := (1 / 2 : ℝ))))
        (measurable_const (a := (1 : ℝ))) (measurable_const (a := (-1 : ℝ))))
  have hv : Measurable (fun p : S =>
      (if decide (majHalf P < p.1.2.2.1) then
        (if p.2.1.2.1 0 ≤ (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2 then (1 : ℝ) else -1)
      else (if p.2.1.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.2.1.1 0) :=
    hJ.smul hw
  have hbase : Measurable (fun p : S =>
      if decide (majHalf P < p.1.2.2.1) then scaledPGrad P p.1.2.1.1 p.1.2.1.2.1 (fineSigma P) p.1.2.1.2.2
      else cutoffBcGrad P p.1.2.1.1 p.1.2.1.2.1 p.1.2.1.2.2) :=
    Measurable.ite hI_set
      ((measurable_scaledPGrad_joint P (fineSigma P)).comp ha)
      ((measurable_cutoffBcGrad_joint P).comp ha)
  have hDz1 : Measurable (fun p : S =>
      (P.G)⁻¹ • (if decide (majHalf P < p.1.2.2.1) then scaledPGrad P p.1.2.1.1 p.1.2.1.2.1 (fineSigma P) p.1.2.1.2.2
        else cutoffBcGrad P p.1.2.1.1 p.1.2.1.2.1 p.1.2.1.2.2) +
      gradBg P • ((if decide (majHalf P < p.1.2.2.1) then
        (if p.2.1.2.1 0 ≤ (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2 then (1 : ℝ) else -1)
      else (if p.2.1.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.2.1.1 0)) :=
    (hbase.const_smul (P.G)⁻¹).add (hv.const_smul (gradBg P))
  have hDz2 : Measurable (fun p : S =>
      (P.G)⁻¹ • cutoffBcGrad P p.1.2.1.1 p.1.2.1.2.1 p.1.2.1.2.2 + gradBg P • p.2.1.1 0) :=
    (((measurable_cutoffBcGrad_joint P).comp ha).const_smul (P.G)⁻¹).add (hw.const_smul (gradBg P))
  have hbr1 : Measurable (fun p : S => (true, p.1.2.1, p.1.2.2.1,
      ((P.G)⁻¹ • (if decide (majHalf P < p.1.2.2.1) then scaledPGrad P p.1.2.1.1 p.1.2.1.2.1 (fineSigma P) p.1.2.1.2.2
        else cutoffBcGrad P p.1.2.1.1 p.1.2.1.2.1 p.1.2.1.2.2) +
      gradBg P • ((if decide (majHalf P < p.1.2.2.1) then
        (if p.2.1.2.1 0 ≤ (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2 then (1 : ℝ) else -1)
      else (if p.2.1.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.2.1.1 0),
      decide (majHalf P < p.1.2.2.1),
      (if decide (majHalf P < p.1.2.2.1) then
        (if p.2.1.2.1 0 ≤ (1 + signProb P p.1.2.1 (p.2.1.1 0) p.2.2) / 2 then (1 : ℝ) else -1)
      else (if p.2.1.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.2.1.1 0))) :=
    (measurable_const (a := true)).prodMk (ha.prodMk (hk.prodMk (hDz1.prodMk (hI.prodMk hv))))
  have hbr2 : Measurable (fun p : S => (true, p.1.2.1, p.1.2.2.1,
      ((P.G)⁻¹ • cutoffBcGrad P p.1.2.1.1 p.1.2.1.2.1 p.1.2.1.2.2 + gradBg P • p.2.1.1 0, false, p.2.1.1 0))) :=
    (measurable_const (a := true)).prodMk (ha.prodMk (hk.prodMk (hDz2.prodMk ((measurable_const (a := false)).prodMk hw))))
  unfold signStepNext
  exact Measurable.ite hdone measurable_fst (Measurable.ite hp8 hbr1 hbr2)

/-- Final single-play signed-Gaussian step kernel `signStepKernel P : HaltingKernel d 1 (GradIn d × ℕ) (GradOut d)`.
Always uses exactly 1 play (`0` on `p > 8`, `radProj (X(W))` on `p ≤ 8`). -/
noncomputable def signStepKernel (P : StageParams d) :
    HaltingKernel d 1 (GradIn d × ℕ) (GradOut d) where
  State := Bool × GradIn d × ℕ × GradOut d
  measState := inferInstance
  sm :=
    { act := fun s c =>
        if scaledP P s.2.1.1 s.2.1.2.1 (fineSigma P) s.2.1.2.2 ≤ 8 then
          radProj P.G (gradX P s.2.1 (c.1 0))
        else 0
      act_mem := fun _ _ => by
        split_ifs
        · exact radProj_mem_unitBall P.hG0 P.hG1 _
        · exact zero_mem_unitBall
      act_meas := by
        have hle : MeasurableSet {p : (Bool × GradIn d × ℕ × GradOut d) × StepCoin d |
            scaledP P p.1.2.1.1 p.1.2.1.2.1 (fineSigma P) p.1.2.1.2.2 ≤ 8} :=
          ((measurable_scaledP_joint P (fineSigma P)).comp
            (measurable_fst.comp (measurable_snd.comp measurable_fst))) measurableSet_Iic
        exact Measurable.ite hle
          (continuous_radProj.measurable.comp ((measurable_gradX_joint P).comp
            ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
              ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)))))
          (measurable_const (a := (0 : EuclideanSpace ℝ (Fin d))))
      next := signStepNext P
      next_meas := measurable_signStepNext P }
  init p := (false, p.1, p.2, (0, false, 0))
  init_meas := (measurable_const (a := false)).prodMk (measurable_fst.prodMk (measurable_snd.prodMk
    (measurable_const (a := ((0 : EuclideanSpace ℝ (Fin d)), false, (0 : EuclideanSpace ℝ (Fin d)))))))
  isDone s := s.1
  isDone_meas := measurable_fst
  isDone_absorbing s c b hs := by unfold signStepNext; simp [hs]
  done_at_N p τ := by
    change (signStepNext P (false, p.1, p.2, (0, false, 0)) (τ 0).1 (τ 0).2).1 = true
    unfold signStepNext
    simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs <;> rfl
  out s := s.2.2.2
  out_meas := measurable_snd.comp (measurable_snd.comp measurable_snd)

private lemma signStepKernel_output_eq (P : StageParams d) (p : GradIn d × ℕ) (τ : Transcript d 1) :
    (signStepKernel P).output p τ =
      (signStepNext P (false, p.1, p.2, (0, false, 0)) (τ 0).1 (τ 0).2).2.2.2 := rfl

/-- Budget of `gradEstKernel P`, equal to `majM0 P + 1`. -/
noncomputable def gradEstBudget (P : StageParams d) : ℕ :=
  0 + (1 * majM0 P + 1)

lemma gradEstBudget_eq (P : StageParams d) : gradEstBudget P = majM0 P + 1 := by
  unfold gradEstBudget; omega

/-- Full `f`-independent gradient estimator kernel `gradEstKernel P : HaltingKernel d (gradEstBudget P) (GradIn d) (GradOut d)`. -/
noncomputable def gradEstKernel (P : StageParams d) :
    HaltingKernel d (gradEstBudget P) (GradIn d) (GradOut d) :=
  (HaltingKernel.pure (fun a : GradIn d => (a, (0 : ℕ)))
    (measurable_id.prodMk measurable_const)).comp
    ((majKernel P).comp (signStepKernel P))

end GradEstKernel

/-! ### Part 4: Exact Majority Binomial Law & Single-Step Sign Law -/

section GradEstAnalysis

variable {d : ℕ}

/-- Exact single-trial success probability of `majStepKernel P` on `scaledP ≤ 8`. -/
noncomputable def majTrialProb (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (a : GradIn d) : ℝ :=
  ∫ w, (f (radProj P.G (gradX P a w)) * majProb P a w true +
    (1 - f (radProj P.G (gradX P a w))) * majProb P a w false) ∂stdGauss d

private lemma majTrialProb_bounds (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) :
    0 ≤ majTrialProb P f a ∧ majTrialProb P f a ≤ 1 := by
  have hpt : ∀ w, 0 ≤ f (radProj P.G (gradX P a w)) * majProb P a w true +
      (1 - f (radProj P.G (gradX P a w))) * majProb P a w false ∧
      f (radProj P.G (gradX P a w)) * majProb P a w true +
      (1 - f (radProj P.G (gradX P a w))) * majProb P a w false ≤ 1 := fun w => by
    have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a w))
    have ht := majProb_bounds P a w true
    have hfa := majProb_bounds P a w false
    exact ⟨by nlinarith, by nlinarith⟩
  unfold majTrialProb
  refine ⟨integral_nonneg fun w => (hpt w).1, ?_⟩
  calc _ ≤ ∫ _w, (1 : ℝ) ∂stdGauss d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun w => (hpt w).1)
          (integrable_const 1) (Filter.Eventually.of_forall fun w => (hpt w).2)
    _ = 1 := by simp

/-- Exact single-step expectation of `majStepKernel P` on `scaledP ≤ 8`. -/
private lemma majStepKernel_step_out (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {a : GradIn d} (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8)
    (k : ℕ) {φ : GradIn d × ℕ → ℝ} (_hφ_meas : Measurable φ) {M : ℝ} (hφ_bd : ∀ p, |φ p| ≤ M) :
    ∫ τ, φ ((majStepKernel P).output (a, k) τ) ∂canMeasure ((majStepKernel P).toBM (a, k)) f =
      majTrialProb P f a * φ (a, k + 1) + (1 - majTrialProb P f a) * φ (a, k) := by
  have hnot8 : ¬(8 < scaledP P a.1 a.2.1 (fineSigma P) a.2.2) := not_lt.mpr hp8
  let g : StepCoin d → Bool → ℝ := fun c b =>
    if c.2.1 0 ≤ majProb P a (c.1 0) b then φ (a, k + 1) else φ (a, k)
  have hout : ∀ τ : Transcript d 1, φ ((majStepKernel P).output (a, k) τ) = g (τ 0).1 (τ 0).2 := fun τ => by
    rw [majStepKernel_output_eq]; unfold majStepNext
    simp only [hnot8, decide_false, Bool.false_eq_true, ↓reduceIte, g]
    split_ifs <;> rfl
  simp_rw [hout]
  have hg_meas : Measurable (Function.uncurry g) := by
    have hu : Measurable (fun p : StepCoin d × Bool => p.1.2.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp measurable_fst))
    have hw : Measurable (fun p : StepCoin d × Bool => p.1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst)
    have hmp : Measurable (fun p : StepCoin d × Bool => majProb P a (p.1.1 0) p.2) := by
      have heq : (fun p : StepCoin d × Bool => majProb P a (p.1.1 0) p.2) =
          fun p => if p.2 = true then majProb P a (p.1.1 0) true else majProb P a (p.1.1 0) false :=
        funext fun p => by cases p.2 <;> simp
      rw [heq]
      exact Measurable.ite (measurable_snd (measurableSet_singleton true))
        ((continuous_majProb_at P a true).measurable.comp hw)
        ((continuous_majProb_at P a false).measurable.comp hw)
    exact Measurable.ite (measurableSet_le hu hmp) measurable_const measurable_const
  rw [integral_canMeasure_one ((majStepKernel P).toBM (a, k)) hf hg_meas (C := max M 0)
    (fun c b => by dsimp [g]; split_ifs <;> exact le_trans (hφ_bd _) (le_max_left _ _))]
  -- Rewrite integrand as a function of `(c.1 0, c.2.1 0)` and apply Fubini on `(stdGauss d).prod unif01`:
  let Φ : EuclideanSpace ℝ (Fin d) × ℝ → ℝ := fun p =>
    f (radProj P.G (gradX P a p.1)) * (if p.2 ≤ majProb P a p.1 true then φ (a, k + 1) else φ (a, k)) +
    (1 - f (radProj P.G (gradX P a p.1))) * (if p.2 ≤ majProb P a p.1 false then φ (a, k + 1) else φ (a, k))
  have hch : ∀ c : StepCoin d, ((majStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c =
      radProj P.G (gradX P a (c.1 0)) := fun _ => rfl
  have heq : (fun c : StepCoin d =>
      f (((majStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c) * g c true +
      (1 - f (((majStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c)) * g c false) =
      fun c => Φ (c.1 0, c.2.1 0) := funext fun c => by dsimp [Φ, g]; rw [hch c]
  rw [heq]
  have hΦ_meas : Measurable Φ := by
    have hf_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ => f (radProj P.G (gradX P a p.1))) :=
      hf.1.comp (continuous_radProj.measurable.comp ((continuous_gradX P a).measurable.comp measurable_fst))
    have ht_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
        if p.2 ≤ majProb P a p.1 true then φ (a, k + 1) else φ (a, k)) :=
      Measurable.ite (measurableSet_le measurable_snd ((continuous_majProb_at P a true).measurable.comp measurable_fst))
        measurable_const measurable_const
    have hf2_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
        if p.2 ≤ majProb P a p.1 false then φ (a, k + 1) else φ (a, k)) :=
      Measurable.ite (measurableSet_le measurable_snd ((continuous_majProb_at P a false).measurable.comp measurable_fst))
        measurable_const measurable_const
    exact (hf_m.mul ht_m).add ((hf_m.const_sub 1).mul hf2_m)
  rw [integral_stepCoinLaw_gauss_unif hΦ_meas]
  have hΦ_int : Integrable Φ ((stdGauss d).prod unif01) :=
    Integrable.of_bound hΦ_meas.aestronglyMeasurable (max M 0) (Filter.Eventually.of_forall fun p => by
      have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a p.1))
      have h1 : |if p.2 ≤ majProb P a p.1 true then φ (a, k + 1) else φ (a, k)| ≤ max M 0 := by
        split_ifs <;> exact le_trans (hφ_bd _) (le_max_left _ _)
      have h2 : |if p.2 ≤ majProb P a p.1 false then φ (a, k + 1) else φ (a, k)| ≤ max M 0 := by
        split_ifs <;> exact le_trans (hφ_bd _) (le_max_left _ _)
      rw [Real.norm_eq_abs]
      dsimp [Φ]
      have htri := abs_add_le
        (f (radProj P.G (gradX P a p.1)) * (if p.2 ≤ majProb P a p.1 true then φ (a, k + 1) else φ (a, k)))
        ((1 - f (radProj P.G (gradX P a p.1))) * (if p.2 ≤ majProb P a p.1 false then φ (a, k + 1) else φ (a, k)))
      rw [abs_mul, abs_mul, abs_of_nonneg hfb.1,
        abs_of_nonneg (show 0 ≤ 1 - f (radProj P.G (gradX P a p.1)) by linarith [hfb.2])] at htri
      nlinarith only [htri, hfb.1, hfb.2, h1, h2, le_max_right M 0])
  rw [MeasureTheory.integral_prod Φ hΦ_int]
  -- Evaluate the inner `unif01` integral using `integral_unif01_binBit`:
  have hinner : ∀ w : EuclideanSpace ℝ (Fin d),
      ∫ u, Φ (w, u) ∂unif01 =
        (f (radProj P.G (gradX P a w)) * majProb P a w true +
          (1 - f (radProj P.G (gradX P a w))) * majProb P a w false) * φ (a, k + 1) +
        (1 - (f (radProj P.G (gradX P a w)) * majProb P a w true +
          (1 - f (radProj P.G (gradX P a w))) * majProb P a w false)) * φ (a, k) := fun w => by
    have hunif_ite : ∀ (q : ℝ), 0 ≤ q → q ≤ 1 →
        ∫ u, (if u ≤ q then φ (a, k + 1) else φ (a, k)) ∂unif01 =
          q * φ (a, k + 1) + (1 - q) * φ (a, k) := fun q hq0 hq1 => by
      have hrew : (fun u : ℝ => if u ≤ q then φ (a, k + 1) else φ (a, k)) =
          fun u => (if binBit q u then (1 : ℝ) else 0) * (φ (a, k + 1) - φ (a, k)) + φ (a, k) := funext fun u => by
        unfold binBit; by_cases h : u ≤ q <;> simp [h]
      have hbi : Integrable (fun u : ℝ => if binBit q u then (1 : ℝ) else 0) unif01 :=
        Integrable.of_bound ((Measurable.ite ((measurable_binBit.comp (measurable_const.prodMk measurable_id))
          (measurableSet_singleton true)) measurable_const measurable_const)).aestronglyMeasurable 1
          (Filter.Eventually.of_forall fun u => by split_ifs <;> simp)
      rw [hrew, integral_add (hbi.mul_const _) (integrable_const _), integral_mul_const,
        integral_unif01_binBit hq0 hq1, integral_const, probReal_univ, one_smul]
      ring
    have hint_t : Integrable (fun u => f (radProj P.G (gradX P a w)) *
        (if u ≤ majProb P a w true then φ (a, k + 1) else φ (a, k))) unif01 :=
      Integrable.of_bound ((Measurable.ite (measurableSet_le measurable_id measurable_const)
        measurable_const measurable_const).const_mul _).aestronglyMeasurable (|f (radProj P.G (gradX P a w))| * max M 0)
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs, abs_mul]
          refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
          split_ifs <;> exact le_trans (hφ_bd _) (le_max_left _ _))
    have hint_f : Integrable (fun u => (1 - f (radProj P.G (gradX P a w))) *
        (if u ≤ majProb P a w false then φ (a, k + 1) else φ (a, k))) unif01 :=
      Integrable.of_bound ((Measurable.ite (measurableSet_le measurable_id measurable_const)
        measurable_const measurable_const).const_mul _).aestronglyMeasurable (|1 - f (radProj P.G (gradX P a w))| * max M 0)
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs, abs_mul]
          refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
          split_ifs <;> exact le_trans (hφ_bd _) (le_max_left _ _))
    dsimp [Φ]
    rw [integral_add hint_t hint_f, integral_const_mul, integral_const_mul,
      hunif_ite _ (majProb_bounds P a w true).1 (majProb_bounds P a w true).2,
      hunif_ite _ (majProb_bounds P a w false).1 (majProb_bounds P a w false).2]
    ring
  simp_rw [hinner]
  have hq_int : Integrable (fun w => f (radProj P.G (gradX P a w)) * majProb P a w true +
      (1 - f (radProj P.G (gradX P a w))) * majProb P a w false) (stdGauss d) := by
    have hf_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) => f (radProj P.G (gradX P a w))) :=
      hf.1.comp (continuous_radProj.measurable.comp (continuous_gradX P a).measurable)
    have hm : Measurable (fun w => f (radProj P.G (gradX P a w)) * majProb P a w true +
        (1 - f (radProj P.G (gradX P a w))) * majProb P a w false) :=
      (hf_w.mul (continuous_majProb_at P a true).measurable).add
        ((hf_w.const_sub 1).mul (continuous_majProb_at P a false).measurable)
    exact Integrable.of_bound hm.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
      have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a w))
      have ht := majProb_bounds P a w true; have hfa := majProb_bounds P a w false
      rw [Real.norm_eq_abs, abs_of_nonneg (by nlinarith)]; nlinarith)
  have hq1_int : Integrable (fun w => 1 - (f (radProj P.G (gradX P a w)) * majProb P a w true +
      (1 - f (radProj P.G (gradX P a w))) * majProb P a w false)) (stdGauss d) :=
    (integrable_const (1 : ℝ)).sub hq_int
  rw [integral_add (hq_int.mul_const _) (hq1_int.mul_const _),
    integral_mul_const, integral_mul_const, integral_sub (integrable_const (1 : ℝ)) hq_int,
    integral_const, probReal_univ, one_smul]
  rfl

/-- Exact `Binomial(m, majTrialProb)` output distribution for `iterKernel (majStepKernel P) m` on `scaledP ≤ 8`. -/
private lemma majKernel_binomial (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {a : GradIn d} (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) :
    ∀ (m k₀ : ℕ) (φ : GradIn d × ℕ → ℝ), Measurable φ → (∃ M : ℝ, ∀ p, |φ p| ≤ M) →
      ∫ τ, φ ((iterKernel (majStepKernel P) m).output (a, k₀) τ)
        ∂canMeasure ((iterKernel (majStepKernel P) m).toBM (a, k₀)) f =
      ∑ j ∈ Finset.range (m + 1),
        (Nat.choose m j : ℝ) * (majTrialProb P f a) ^ j * (1 - majTrialProb P f a) ^ (m - j) *
          φ (a, k₀ + j)
  | 0, k₀, φ, _, _ => by
      have : IsProbabilityMeasure (canMeasure ((iterKernel (majStepKernel P) 0).toBM (a, k₀)) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have h0 : ∀ τ : Transcript d (1 * 0), φ ((iterKernel (majStepKernel P) 0).output (a, k₀) τ) = φ (a, k₀) :=
        fun _ => rfl
      simp_rw [h0]; simp [integral_const, probReal_univ]
  | m + 1, k₀, φ, hφ_meas, ⟨M, hφ_bd⟩ => by
      have ⟨hq0, hq1⟩ := majTrialProb_bounds P hf a
      set q := majTrialProb P f a
      change ∫ τ, φ (((iterKernel (majStepKernel P) m).comp (majStepKernel P)).output (a, k₀) τ)
        ∂canMeasure (((iterKernel (majStepKernel P) m).comp (majStepKernel P)).toBM (a, k₀)) f = _
      rw [HaltingKernel.integral_comp_out (iterKernel (majStepKernel P) m) (majStepKernel P) (a, k₀) hf
        hφ_meas (C := M) hφ_bd]
      -- Note `iterKernel (majStepKernel P) m` preserves the first coordinate `a`!
      have hpres : ∀ (n : ℕ) (p : GradIn d × ℕ) (τ : Transcript d (1 * n)),
          ((iterKernel (majStepKernel P) n).output p τ).1 = p.1 := by
        intro n; induction n with
        | zero => intro p _; rfl
        | succ n ih =>
            intro p τ
            obtain ⟨k1, hk1_mem, _⟩ := (iterKernel (majStepKernel P) n).existsUnique_haltEvent p
              (takeTranscript (1 * n) (Nat.le_add_right _ _) τ)
            change (((iterKernel (majStepKernel P) n).comp (majStepKernel P)).output p τ).1 = p.1
            rw [HaltingKernel.comp_output_of_haltEvent _ _ p τ k1 hk1_mem]
            rw [majStepKernel_output_fst]
            let τ1 : Transcript d (1 * n) := fun i =>
              if h : i.1 < k1.1 then τ ⟨i.1, by have := k1.2; omega⟩ else (((fun _ => 0), (fun _ => 0), 0), false)
            have hst_eq : (iterKernel (majStepKernel P) n).sm.runState ((iterKernel (majStepKernel P) n).init p) τ1 =
                (iterKernel (majStepKernel P) n).sm.runState ((iterKernel (majStepKernel P) n).init p)
                  (takeTranscript k1.1 (by have := k1.2; omega) τ) := by
              have htk : takeTranscript k1.1 (Nat.le_of_lt_succ k1.2) τ1 =
                  takeTranscript k1.1 (by have := k1.2; omega) τ := by
                funext i; dsimp [takeTranscript, τ1]; simp [i.2]
              have hdone : (iterKernel (majStepKernel P) n).isDone
                  ((iterKernel (majStepKernel P) n).stateAt p k1.1 (Nat.le_of_lt_succ k1.2) τ1) = true := by
                dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk1_mem.2
              have := (iterKernel (majStepKernel P) n).stateAt_eq_of_isDone p τ1 (Nat.le_of_lt_succ k1.2) le_rfl hdone
              dsimp [HaltingKernel.stateAt] at this
              have htk_id : takeTranscript (1 * n) le_rfl τ1 = τ1 := rfl
              rw [← htk_id, this, htk]
            rw [← hst_eq]; exact ih p τ1
      let ψ : GradIn d × ℕ → ℝ := fun p => q * φ (p.1, p.2 + 1) + (1 - q) * φ p
      have hψ_meas : Measurable ψ :=
        ((hφ_meas.comp (measurable_fst.prodMk ((Measurable.of_discrete (f := fun k : ℕ => k + 1)).comp measurable_snd))).const_mul q).add
          (hφ_meas.const_mul (1 - q))
      have hψ_bd : ∀ p, |ψ p| ≤ max M 0 := fun p => by
        dsimp [ψ]
        have htri := abs_add_le (q * φ (p.1, p.2 + 1)) ((1 - q) * φ p)
        rw [abs_mul, abs_mul, abs_of_nonneg hq0, abs_of_nonneg (show 0 ≤ 1 - q by linarith [hq1])] at htri
        nlinarith only [htri, hq0, hq1, hφ_bd (p.1, p.2 + 1), hφ_bd p, le_max_left M 0, le_max_right M 0]
      have hcongr : ∀ τ₁, (∫ τ₂, φ ((majStepKernel P).output ((iterKernel (majStepKernel P) m).output (a, k₀) τ₁) τ₂)
          ∂canMeasure ((majStepKernel P).toBM ((iterKernel (majStepKernel P) m).output (a, k₀) τ₁)) f) =
          ψ ((iterKernel (majStepKernel P) m).output (a, k₀) τ₁) := fun τ₁ => by
        have ha_eq := hpres m (a, k₀) τ₁
        set out1 := (iterKernel (majStepKernel P) m).output (a, k₀) τ₁
        have hp_eq : out1 = (a, out1.2) := Prod.ext ha_eq rfl
        rw [hp_eq, majStepKernel_step_out P hf hp8 out1.2 hφ_meas hφ_bd]
      simp_rw [hcongr]
      rw [majKernel_binomial P hf hp8 m k₀ ψ hψ_meas ⟨max M 0, hψ_bd⟩]
      -- Pascal's triangle algebraic identity!
      dsimp only [ψ]
      have hsplit : ∑ j ∈ Finset.range (m + 1), (Nat.choose m j : ℝ) * q ^ j * (1 - q) ^ (m - j) *
            (q * φ (a, k₀ + j + 1) + (1 - q) * φ (a, k₀ + j)) =
          (∑ j ∈ Finset.range (m + 1), (Nat.choose m j : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1))) +
          (∑ j ∈ Finset.range (m + 1), (Nat.choose m j : ℝ) * q ^ j * (1 - q) ^ (m + 1 - j) * φ (a, k₀ + j)) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j hj => ?_
        have hjm : j ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
        have hpow_sub : m + 1 - j = (m - j) + 1 := by omega
        rw [hpow_sub, pow_succ, pow_succ, show k₀ + (j + 1) = k₀ + j + 1 by omega]; ring
      rw [hsplit]
      -- Peel `j = 0` from 2nd sum and `j = m` from 1st sum, then match `j ∈ Finset.range m`:
      have hS1 : ∑ j ∈ Finset.range (m + 1), (Nat.choose m j : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1)) =
          (∑ j ∈ Finset.range m, (Nat.choose m j : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1))) +
          q ^ (m + 1) * φ (a, k₀ + (m + 1)) := by
        rw [Finset.sum_range_succ]; simp
      have hS2 : ∑ j ∈ Finset.range (m + 1), (Nat.choose m j : ℝ) * q ^ j * (1 - q) ^ (m + 1 - j) * φ (a, k₀ + j) =
          (1 - q) ^ (m + 1) * φ (a, k₀) +
          ∑ j ∈ Finset.range m, (Nat.choose m (j + 1) : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1)) := by
        rw [Finset.sum_range_succ']
        simp only [Nat.choose_zero_right, Nat.cast_one, pow_zero, one_mul, Nat.sub_zero, add_zero,
          Nat.succ_sub_succ_eq_sub]
        ring
      have hR : ∑ j ∈ Finset.range (m + 1 + 1), (Nat.choose (m + 1) j : ℝ) * q ^ j * (1 - q) ^ (m + 1 - j) * φ (a, k₀ + j) =
          (1 - q) ^ (m + 1) * φ (a, k₀) +
          (∑ j ∈ Finset.range m, (Nat.choose (m + 1) (j + 1) : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1))) +
          q ^ (m + 1) * φ (a, k₀ + (m + 1)) := by
        rw [Finset.sum_range_succ, Finset.sum_range_succ']
        simp only [Nat.choose_self, Nat.cast_one, one_mul, Nat.sub_self, pow_zero, mul_one,
          Nat.choose_zero_right, Nat.sub_zero, add_zero, Nat.succ_sub_succ_eq_sub]
        ring
      rw [hS1, hS2, hR]
      have hmid : (∑ j ∈ Finset.range m, (Nat.choose m j : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1))) +
          (∑ j ∈ Finset.range m, (Nat.choose m (j + 1) : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1))) =
          ∑ j ∈ Finset.range m, (Nat.choose (m + 1) (j + 1) : ℝ) * q ^ (j + 1) * (1 - q) ^ (m - j) * φ (a, k₀ + (j + 1)) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Nat.choose_succ_succ]; push_cast; ring
      linarith only [hmid]

/-- Exact majority probability `P(majHalf P < count) = majPoly (majHalf P) (majTrialProb P f a)` on `p ≤ 8`. -/
private lemma majKernel_prob_true (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {a : GradIn d} (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) :
    ∫ τ, (if majHalf P < ((majKernel P).output (a, 0) τ).2 then (1 : ℝ) else 0)
      ∂canMeasure ((majKernel P).toBM (a, 0)) f =
    majPoly (majHalf P) (majTrialProb P f a) := by
  let φ : GradIn d × ℕ → ℝ := fun p => if majHalf P < p.2 then 1 else 0
  have hφ_meas : Measurable φ :=
    (Measurable.of_discrete (f := fun k : ℕ => if majHalf P < k then (1 : ℝ) else 0)).comp measurable_snd
  have h1 := majKernel_binomial P hf hp8 (majM0 P) 0 φ hφ_meas ⟨1, fun p => by dsimp [φ]; split_ifs <;> norm_num⟩
  change ∫ τ, φ ((iterKernel (majStepKernel P) (majM0 P)).output (a, 0) τ)
      ∂canMeasure ((iterKernel (majStepKernel P) (majM0 P)).toBM (a, 0)) f = _
  rw [h1]
  unfold majPoly majM0
  set r := majHalf P
  set q := majTrialProb P f a
  have hsplit : ∑ j ∈ Finset.range (2 * r + 1 + 1), (Nat.choose (2 * r + 1) j : ℝ) * q ^ j * (1 - q) ^ (2 * r + 1 - j) * φ (a, 0 + j) =
      (∑ j ∈ Finset.range (r + 1), (Nat.choose (2 * r + 1) j : ℝ) * q ^ j * (1 - q) ^ (2 * r + 1 - j) * φ (a, 0 + j)) +
      (∑ j ∈ Finset.Icc (r + 1) (2 * r + 1), (Nat.choose (2 * r + 1) j : ℝ) * q ^ j * (1 - q) ^ (2 * r + 1 - j) * φ (a, 0 + j)) := by
    have hdisj : Disjoint (Finset.range (r + 1)) (Finset.Icc (r + 1) (2 * r + 1)) :=
      Finset.disjoint_left.mpr fun j hj1 hj2 => by
        have := Finset.mem_range.mp hj1; have := (Finset.mem_Icc.mp hj2).1; omega
    have hunion : Finset.range (r + 1) ∪ Finset.Icc (r + 1) (2 * r + 1) = Finset.range (2 * r + 1 + 1) := by
      ext j; simp only [Finset.mem_union, Finset.mem_range, Finset.mem_Icc]; omega
    rw [← hunion, Finset.sum_union hdisj]
  rw [hsplit]
  have hz : ∑ j ∈ Finset.range (r + 1), (Nat.choose (2 * r + 1) j : ℝ) * q ^ j * (1 - q) ^ (2 * r + 1 - j) * φ (a, 0 + j) = 0 :=
    Finset.sum_eq_zero fun j hj => by
      have hlt := Finset.mem_range.mp hj
      have hnot : ¬(majHalf P < j) := by dsimp [r] at hlt; omega
      simp only [φ, Nat.zero_add, hnot, ↓reduceIte, mul_zero]
  rw [hz, zero_add]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hge := (Finset.mem_Icc.mp hj).1
  have hgt : majHalf P < j := by dsimp [r] at hge; omega
  simp only [φ, Nat.zero_add, hgt, ↓reduceIte, mul_one]; ring

/-- Expected active cost of `majKernel P`: `0` on `p > 8`, and `≤ m_0 * (scaledF - f_*)` on `p ≤ 8`. -/
private lemma majKernel_expected_activeCost_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) :
    ∫ τ, (majKernel P).activeCost (a, 0) f τ ∂canMeasure ((majKernel P).toBM (a, 0)) f ≤
      if scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 then
        (majM0 P : ℝ) * (scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1)
      else 0 := by
  let S : Set (GradIn d × ℕ) := {p | p.1 = a}
  have hpres : ∀ p ∈ S, ∀ τ : Transcript d 1, (majStepKernel P).output p τ ∈ S := fun p hp τ => by
    dsimp [S] at hp ⊢; rw [majStepKernel_output_fst]; exact hp
  by_cases hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8
  · simp only [hp8, ↓reduceIte]
    have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
    have hnn : 0 ≤ scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1 := by
      have h1 : ∀ w, ⨅ x : UnitBall d, f x.1 ≤ radExt f P.G (gradX P a w) := fun w =>
        le_trans (ciInf_le hbdd ⟨radProj P.G (gradX P a w), radProj_mem_unitBall P.hG0 P.hG1 _⟩)
          (f_radProj_le_radExt hf P.hG0 P.hG1 _)
      have hF_int : Integrable (fun w => radExt f P.G (gradX P a w)) (stdGauss d) := by
        have hpg : HasPolyGrowth (fun w => radExt f P.G (gradX P a w)) :=
          hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P))
            (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
              (mul_nonneg (matOpNorm_nonneg a.2.1) (fineSigma_pos P).le)) fun w₁ w₂ => by
            calc |radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)|
                ≤ (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := radExt_lipschitz hf P.hG0 P.hG1 _ _
              _ ≤ (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖) := by
                  refine mul_le_mul_of_nonneg_left ?_ (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
                  unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                  have := norm_matApply_le a.2.1 (fineSigma P • (w₁ - w₂))
                  rwa [norm_smul, Real.norm_eq_abs, abs_of_pos (fineSigma_pos P), ← mul_assoc] at this
              _ = _ := by ring
        simpa using integrable_hasPolyGrowth_shift hpg 0
      have hle := integral_mono (integrable_const _) hF_int h1
      rw [integral_const, probReal_univ, one_smul] at hle
      exact sub_nonneg.mpr hle
    have hstep : ∀ p ∈ S,
        ∫ τ, (majStepKernel P).activeCost p f τ ∂canMeasure ((majStepKernel P).toBM p) f ≤
          scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1 := fun p hp => by
      rcases p with ⟨a', k'⟩; dsimp [S] at hp; rcases hp.symm with rfl
      have hnot8 : ¬(8 < scaledP P a.1 a.2.1 (fineSigma P) a.2.2) := not_lt.mpr hp8
      have hcost : ∀ τ : Transcript d 1,
          (majStepKernel P).activeCost (a, k') f τ =
            f (radProj P.G (gradX P a ((τ 0).1.1 0))) - ⨅ x : UnitBall d, f x.1 := fun τ => by
        unfold HaltingKernel.activeCost
        rw [Fin.sum_univ_one]
        dsimp [HaltingKernel.stateAt, HaltingKernel.toBM, majStepKernel, StateMachine.toBinarizedMachine,
          StateMachine.runState, machineAction]
        simp [hnot8]
      simp_rw [hcost]
      have hmeas_g : Measurable (Function.uncurry fun (c : StepCoin d) (_ : Bool) =>
          f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) :=
        (hf.1.comp (continuous_radProj.measurable.comp ((continuous_gradX P a).measurable.comp
          ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst))))).sub_const _
      rw [integral_canMeasure_one ((majStepKernel P).toBM (a, k')) hf
        (g := fun c _ => f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) hmeas_g (C := 1) (fun c _ => by
        have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a (c.1 0)))
        have hinf : 0 ≤ ⨅ x : UnitBall d, f x.1 :=
          haveI : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
          le_ciInf fun x => (hf.2.2 x.1 x.2).1
        have hsub_nn : 0 ≤ f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1 :=
          sub_nonneg.mpr (ciInf_le hbdd ⟨_, radProj_mem_unitBall P.hG0 P.hG1 _⟩)
        rw [abs_of_nonneg hsub_nn]; linarith)]
      have hsimp : ∀ c : StepCoin d,
          f (((majStepKernel P).toBM (a, k')).choose 0 Fin.elim0 c) *
            (f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) +
          (1 - f (((majStepKernel P).toBM (a, k')).choose 0 Fin.elim0 c)) *
            (f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) =
          f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1 := fun c => by ring
      simp_rw [hsimp]
      have hm_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
          f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) :=
        (hf.1.comp (continuous_radProj.measurable.comp (continuous_gradX P a).measurable)).sub measurable_const
      have hmp0 : Measurable (fun c : StepCoin d => c.1 0) := (measurable_pi_apply 0).comp measurable_fst
      have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d) hmp0.aemeasurable
        (by rw [stepCoinLaw_map_gauss_zero d]; exact hm_w.aestronglyMeasurable) (f := fun w => f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1)
      rw [stepCoinLaw_map_gauss_zero d] at hmap
      rw [← hmap]
      have hint_f : Integrable (fun w => f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) (stdGauss d) :=
        Integrable.of_bound hm_w.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
          have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a w))
          have hinf : 0 ≤ ⨅ x : UnitBall d, f x.1 :=
            haveI : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
            le_ciInf fun x => (hf.2.2 x.1 x.2).1
          rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr (ciInf_le hbdd ⟨_, radProj_mem_unitBall P.hG0 P.hG1 _⟩))]
          linarith)
      have hint_e : Integrable (fun w => radExt f P.G (gradX P a w) - ⨅ x : UnitBall d, f x.1) (stdGauss d) := by
        have hpg : HasPolyGrowth (fun w => radExt f P.G (gradX P a w)) :=
          hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P))
            (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
              (mul_nonneg (matOpNorm_nonneg a.2.1) (fineSigma_pos P).le)) fun w₁ w₂ => by
            calc |radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)|
                ≤ (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := radExt_lipschitz hf P.hG0 P.hG1 _ _
              _ ≤ (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖) := by
                  refine mul_le_mul_of_nonneg_left ?_ (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
                  unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                  have := norm_matApply_le a.2.1 (fineSigma P • (w₁ - w₂))
                  rwa [norm_smul, Real.norm_eq_abs, abs_of_pos (fineSigma_pos P), ← mul_assoc] at this
              _ = _ := by ring
        exact (by simpa using integrable_hasPolyGrowth_shift hpg 0 : Integrable _ (stdGauss d)).sub (integrable_const _)
      calc ∫ w, (f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d
          ≤ ∫ w, (radExt f P.G (gradX P a w) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d :=
            integral_mono hint_f hint_e fun w => sub_le_sub_right (f_radProj_le_radExt hf P.hG0 P.hG1 _) _
        _ = scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1 := by
            rw [integral_sub (hint_e.add (integrable_const (⨅ x : UnitBall d, f x.1)) |>.congr
                (Filter.Eventually.of_forall fun w => by dsimp only [Pi.add_apply]; ring))
              (integrable_const _), integral_const, probReal_univ, one_smul]
            rfl
    exact (iterKernel_expected_activeCost_le (majStepKernel P) hf hnn hpres hstep (majM0 P) (a, 0) rfl).2
  · simp only [hp8, ↓reduceIte]
    have hgt8 : 8 < scaledP P a.1 a.2.1 (fineSigma P) a.2.2 := lt_of_not_ge hp8
    have hstep0 : ∀ p ∈ S,
        ∫ τ, (majStepKernel P).activeCost p f τ ∂canMeasure ((majStepKernel P).toBM p) f ≤ 0 := fun p hp => by
      rcases p with ⟨a', k'⟩; dsimp [S] at hp; rcases hp.symm with rfl
      have hz : ∀ τ : Transcript d 1, (majStepKernel P).activeCost (a, k') f τ = 0 := fun τ => by
        unfold HaltingKernel.activeCost; rw [Fin.sum_univ_one]
        dsimp [HaltingKernel.stateAt, majStepKernel, StateMachine.runState]
        simp [hgt8]
      simp_rw [hz]; simp
    have h1 := (iterKernel_expected_activeCost_le (majStepKernel P) hf le_rfl hpres hstep0 (majM0 P) (a, 0) rfl).2
    simpa [majKernel] using h1

private lemma stdGauss_integral_id_eq_zero (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), w ∂stdGauss d = 0 := by
  let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
  have hm := MeasureTheory.integral_map (μ := stdGauss d) eNeg.continuous.measurable.aemeasurable
    (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact continuous_id.aestronglyMeasurable) (f := id)
  rw [stdGauss_map_linearIsometryEquiv eNeg] at hm
  have hneg : ∫ w, eNeg w ∂stdGauss d = -(∫ w, w ∂stdGauss d) := by
    change ∫ w, -w ∂stdGauss d = _; rw [integral_neg]
  ext i
  have hi := congrArg (fun v : EuclideanSpace ℝ (Fin d) => v.ofLp i) (hm.trans hneg)
  simp only [id, PiLp.neg_apply, PiLp.zero_apply] at hi ⊢; linarith

private lemma signStepKernel_ratio_le (P : StageParams d) (hL20 : 20 ≤ P.L) :
    20 * fineA P * P.L / P.G ≤ (1 / 10 : ℝ) * gradBg P := by
  have hG0 := P.hG0
  unfold gradBg
  have hL49 : (200 : ℝ) ≤ P.L ^ 49 := by
    have h1 : (20 : ℝ) ^ 2 ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL20 2
    have h2 : P.L ^ 2 ≤ P.L ^ 49 := pow_le_pow_right₀ P.L_ge_one (by omega)
    linarith
  have hmul : 200 * (fineA P * P.L) ≤ fineA P * P.L ^ 50 := by
    calc 200 * (fineA P * P.L) ≤ P.L ^ 49 * (fineA P * P.L) :=
          mul_le_mul_of_nonneg_right hL49 (mul_pos (fineA_pos P) P.L_pos).le
      _ = fineA P * P.L ^ 50 := by ring
  rw [show (1 / 10 : ℝ) * (fineA P * P.L ^ 50 / P.G) = (fineA P * P.L ^ 50) / (10 * P.G) by ring,
    div_le_div_iff₀ hG0 (by positivity)]
  nlinarith only [hmul, hG0]

private lemma signStepKernel_signProb_raw (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ))
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) (w : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    signProb P a w b = gradY P a w b / P.L ^ 50 := by
  have ⟨_, hY_bd, _⟩ := gradY_and_signP_exact P hf hL20 hA hp8
  unfold signProb
  have hnn : 0 ≤ gradY P a w b / P.L ^ 50 := div_nonneg (hY_bd w b).1 (pow_pos P.L_pos 50).le
  have hle : gradY P a w b / P.L ^ 50 ≤ 1 / 2 := by
    have hL49 : (20 : ℝ) ≤ P.L ^ 49 :=
      le_trans (by simpa [pow_one] using hL20) (pow_le_pow_right₀ P.L_ge_one (by omega : 1 ≤ 49))
    have hden : 20 * P.L ≤ P.L ^ 50 := by
      calc 20 * P.L ≤ P.L ^ 49 * P.L := mul_le_mul_of_nonneg_right hL49 P.L_pos.le
        _ = P.L ^ 50 := by ring
    rw [div_le_iff₀ (pow_pos P.L_pos 50)]; linarith [(hY_bd w b).2]
  rw [min_eq_right hle, max_eq_right hnn]

private lemma signStepKernel_law_w (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) (k : ℕ) :
    (canMeasure ((signStepKernel P).toBM (a, k)) f).map (fun τ : Transcript d 1 => (τ 0).1.1 0) = stdGauss d := by
  set μ := canMeasure ((signStepKernel P).toBM (a, k)) f
  have hm0 : Measurable (fun τ : Transcript d 1 => (τ 0).1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply 0)))
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  ext s hs
  rw [Measure.map_apply hm0 hs]
  have h1 := integral_canMeasure_one ((signStepKernel P).toBM (a, k)) hf
    (g := fun c _ => s.indicator (fun _ => (1 : ℝ)) (c.1 0))
    ((measurable_const.indicator hs).comp ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst)))
    (C := 1) (fun c _ => by by_cases h : c.1 0 ∈ s <;> simp [Set.indicator, h])
  have hsimp : ∀ c : StepCoin d,
      f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c) * s.indicator (fun _ => (1 : ℝ)) (c.1 0) +
      (1 - f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c)) * s.indicator (fun _ => (1 : ℝ)) (c.1 0) =
      s.indicator (fun _ => (1 : ℝ)) (c.1 0) := fun c => by ring
  simp_rw [hsimp] at h1
  have hL : (μ ((fun τ : Transcript d 1 => (τ 0).1.1 0) ⁻¹' s)).toReal =
      ∫ τ, s.indicator (fun _ => (1 : ℝ)) ((τ 0).1.1 0) ∂μ := by
    have hi := integral_indicator_const (μ := μ) (1 : ℝ) (hm0 hs)
    have heq : ((fun τ : Transcript d 1 => (τ 0).1.1 0) ⁻¹' s).indicator (fun _ : Transcript d 1 => (1 : ℝ)) =
        fun τ => s.indicator (fun _ => (1 : ℝ)) ((τ 0).1.1 0) := funext fun τ => by
      by_cases h : (τ 0).1.1 0 ∈ s <;> simp [Set.indicator, h]
    rw [heq] at hi; simpa [Measure.real] using hi.symm
  have hR : (stdGauss d s).toReal = ∫ c, s.indicator (fun _ => (1 : ℝ)) (c.1 0) ∂stepCoinLaw d := by
    have hmp0 : Measurable (fun c : StepCoin d => c.1 0) := (measurable_pi_apply 0).comp measurable_fst
    have hm := MeasureTheory.integral_map (μ := stepCoinLaw d) hmp0.aemeasurable
      (by rw [stepCoinLaw_map_gauss_zero d]; exact (measurable_const.indicator hs).aestronglyMeasurable)
      (f := s.indicator (fun _ => (1 : ℝ)))
    rw [stepCoinLaw_map_gauss_zero d] at hm
    rw [← hm, integral_indicator_const (1 : ℝ) hs]; simp [Measure.real]
  have hreal : (μ ((fun τ : Transcript d 1 => (τ 0).1.1 0) ⁻¹' s)).toReal = (stdGauss d s).toReal := by
    rw [hL, h1, hR]
  exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp hreal

private lemma signStepKernel_step_law_le8 (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ))
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) (k : ℕ)
    {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ_meas : Measurable φ) (hφ_ex : ∃ M : ℝ, ∀ x, |φ x| ≤ M) :
    ∫ τ, φ (coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
      ((signStepKernel P).output (a, k) τ).2.2) ∂canMeasure ((signStepKernel P).toBM (a, k)) f =
      ∫ x, φ x ∂stdGauss d := by
  set μ := canMeasure ((signStepKernel P).toBM (a, k)) f
  set I0 := decide (majHalf P < k)
  have hG0 := P.hG0; have hG1 := P.hG1
  have ⟨_, _, hSP_eq⟩ := gradY_and_signP_exact P hf hL20 hA hp8
  have hsp_raw := signStepKernel_signProb_raw P hf hL20 hA hp8
  let Jfun : StepCoin d → Bool → ℝ := fun c b =>
    if I0 then (if c.2.1 0 ≤ (1 + signProb P a (c.1 0) b) / 2 then (1 : ℝ) else -1)
    else (if c.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)
  let baseVec : EuclideanSpace ℝ (Fin d) :=
    if I0 then scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 else cutoffBcGrad P a.1 a.2.1 a.2.2
  have hout : ∀ τ : Transcript d 1,
      (signStepKernel P).output (a, k) τ =
        ((P.G)⁻¹ • baseVec + gradBg P • (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0),
         I0, Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0) := fun τ => by
    rw [signStepKernel_output_eq]; unfold signStepNext
    simp only [Bool.false_eq_true, ↓reduceIte, hp8, Jfun, baseVec, I0]
  have hOU := gradSignDensity_isOUDensity P hf a
  rcases hφ_ex with ⟨M, hφ_bd⟩
  let T : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := coupledGauss P f a I0
  have hT_meas : Measurable T := measurable_coupledGauss_fixed P hf a I0
  have hrew_out : ∀ τ : Transcript d 1,
      φ (coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
        ((signStepKernel P).output (a, k) τ).2.2) =
      φ (T (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0)) := fun τ => by rw [hout τ]
  simp_rw [hrew_out]
  have hJ_meas : Measurable (Function.uncurry Jfun) := by
    have hu : Measurable (fun p : StepCoin d × Bool => p.1.2.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp measurable_fst))
    have hw : Measurable (fun p : StepCoin d × Bool => p.1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst)
    have hsp0 : Measurable (fun p : StepCoin d × Bool => signProb P a (p.1.1 0) p.2) := by
      have heq : (fun p : StepCoin d × Bool => signProb P a (p.1.1 0) p.2) =
          fun p => if p.2 = true then signProb P a (p.1.1 0) true else signProb P a (p.1.1 0) false :=
        funext fun p => by cases p.2 <;> simp
      rw [heq]
      exact Measurable.ite (measurable_snd (measurableSet_singleton true))
        ((continuous_signProb_at P a true).measurable.comp hw)
        ((continuous_signProb_at P a false).measurable.comp hw)
    have hsp : Measurable (fun p : StepCoin d × Bool => (1 + signProb P a (p.1.1 0) p.2) / 2) :=
      (hsp0.const_add 1).div_const 2
    dsimp [Function.uncurry, Jfun]; split_ifs
    · exact Measurable.ite (measurableSet_le hu hsp) measurable_const measurable_const
    · exact Measurable.ite (measurableSet_le hu measurable_const) measurable_const measurable_const
  have hg_meas : Measurable (Function.uncurry fun (c : StepCoin d) (b : Bool) => φ (T (Jfun c b • c.1 0))) :=
    hφ_meas.comp (hT_meas.comp (hJ_meas.smul ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst))))
  rw [integral_canMeasure_one ((signStepKernel P).toBM (a, k)) hf
    (g := fun c b => φ (T (Jfun c b • c.1 0))) hg_meas (C := max M 0)
    (fun c b => le_trans (hφ_bd _) (le_max_left _ _))]
  let Φ : EuclideanSpace ℝ (Fin d) × ℝ → ℝ := fun p =>
    f (radProj P.G (gradX P a p.1)) *
      φ (T ((if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
            else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.1)) +
    (1 - f (radProj P.G (gradX P a p.1))) *
      φ (T ((if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
            else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.1))
  have hch : ∀ c : StepCoin d, ((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c =
      radProj P.G (gradX P a (c.1 0)) := fun c => by
    dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine, signStepKernel, StateMachine.runState]
    simp [hp8]
  have heq_coin : (fun c : StepCoin d =>
      f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c) * φ (T (Jfun c true • c.1 0)) +
      (1 - f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c)) * φ (T (Jfun c false • c.1 0))) =
      fun c => Φ (c.1 0, c.2.1 0) := funext fun c => by dsimp [Φ, Jfun]; rw [hch c]
  rw [heq_coin]
  have hΦ_meas : Measurable Φ := by
    have hf_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ => f (radProj P.G (gradX P a p.1))) :=
      hf.1.comp (continuous_radProj.measurable.comp ((continuous_gradX P a).measurable.comp measurable_fst))
    have hpart : ∀ b : Bool, Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
        φ (T ((if I0 then (if p.2 ≤ (1 + signProb P a p.1 b) / 2 then (1 : ℝ) else -1)
              else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.1))) := fun b => by
      have hc : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
          if I0 then (if p.2 ≤ (1 + signProb P a p.1 b) / 2 then (1 : ℝ) else -1)
          else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) := by
        split_ifs
        · exact meas_ite (measurableSet_le measurable_snd
            ((((continuous_signProb_at P a b).measurable.comp measurable_fst).const_add 1).div_const 2))
            measurable_const measurable_const
        · exact meas_ite (measurableSet_le measurable_snd measurable_const) measurable_const measurable_const
      exact meas_comp_eq (meas_comp_eq hφ_meas hT_meas (fun _ => rfl)) (meas_smul hc measurable_fst) (fun _ => rfl)
    exact (hf_m.mul (hpart true)).add ((hf_m.const_sub 1).mul (hpart false))
  rw [integral_stepCoinLaw_gauss_unif hΦ_meas]
  have hΦ_int : Integrable Φ ((stdGauss d).prod unif01) :=
    Integrable.of_bound hΦ_meas.aestronglyMeasurable (max M 0) (Filter.Eventually.of_forall fun p => by
      have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a p.1))
      rw [Real.norm_eq_abs]; dsimp [Φ]
      set v1 := φ (T ((if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
            else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.1))
      set v2 := φ (T ((if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
            else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) • p.1))
      have htri := abs_add_le (f (radProj P.G (gradX P a p.1)) * v1)
        ((1 - f (radProj P.G (gradX P a p.1))) * v2)
      rw [abs_mul, abs_mul, abs_of_nonneg hfb.1,
        abs_of_nonneg (show 0 ≤ 1 - f (radProj P.G (gradX P a p.1)) by linarith [hfb.2])] at htri
      have hv1 : |v1| ≤ M := hφ_bd _
      have hv2 : |v2| ≤ M := hφ_bd _
      nlinarith only [htri, hfb.1, hfb.2, hv1, hv2, le_max_left M 0, le_max_right M 0])
  rw [MeasureTheory.integral_prod Φ hΦ_int]
  -- Helper to integrate `u ↦ φ(T((if u ≤ q then 1 else -1) • w))` over `unif01`:
  have hunif_sign : ∀ (w : EuclideanSpace ℝ (Fin d)) (q : ℝ), 0 ≤ q → q ≤ 1 →
      ∫ u, φ (T ((if u ≤ q then (1 : ℝ) else -1) • w)) ∂unif01 =
        q * φ (T w) + (1 - q) * φ (T (-w)) := fun w q hq0 hq1 => by
    have hrew : (fun u : ℝ => φ (T ((if u ≤ q then (1 : ℝ) else -1) • w))) =
        fun u => (if binBit q u then (1 : ℝ) else 0) * (φ (T w) - φ (T (-w))) + φ (T (-w)) := funext fun u => by
      unfold binBit; by_cases h : u ≤ q <;> simp [h]
    have hbi : Integrable (fun u : ℝ => if binBit q u then (1 : ℝ) else 0) unif01 :=
      Integrable.of_bound ((Measurable.ite ((measurable_binBit.comp (measurable_const.prodMk measurable_id))
        (measurableSet_singleton true)) measurable_const measurable_const)).aestronglyMeasurable 1
        (Filter.Eventually.of_forall fun u => by split_ifs <;> simp)
    rw [hrew, integral_add (hbi.mul_const _) (integrable_const _), integral_mul_const,
      integral_unif01_binBit hq0 hq1, integral_const, probReal_univ, one_smul]; ring
  -- Split on `I0 = true` vs `I0 = false`:
  cases hI0 : I0
  · -- `I0 = false`: `T = id`, `J = ±1` symmetric (prob `1/2`)!
    have hT_id : ∀ x, T x = x := fun x => by dsimp [T, coupledGauss]; rw [hI0]; simp
    have hinner : ∀ w, ∫ u, Φ (w, u) ∂unif01 = (1 / 2 : ℝ) * φ w + (1 / 2 : ℝ) * φ (-w) := fun w => by
      dsimp [Φ]; simp only [hI0, Bool.false_eq_true, ↓reduceIte]
      have hint_u : Integrable (fun u : ℝ => φ (T ((if u ≤ (1 / 2 : ℝ) then (1 : ℝ) else -1) • w))) unif01 :=
        Integrable.of_bound
          (meas_comp_eq (meas_comp_eq hφ_meas hT_meas (fun _ => rfl))
            (meas_smul (meas_ite (measurableSet_le measurable_id measurable_const) measurable_const measurable_const)
              measurable_const) (fun _ => rfl)).aestronglyMeasurable
          (max M 0)
          (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact le_trans (hφ_bd _) (le_max_left _ _))
      rw [integral_add (hint_u.const_mul _) (hint_u.const_mul _), integral_const_mul, integral_const_mul,
        hunif_sign w (1 / 2) (by norm_num) (by norm_num), hT_id w, hT_id (-w)]
      ring
    simp_rw [hinner]
    have hint_p : Integrable φ (stdGauss d) :=
      Integrable.of_bound hφ_meas.aestronglyMeasurable (max M 0)
        (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact le_trans (hφ_bd x) (le_max_left _ _))
    have hint_m : Integrable (fun w => φ (-w)) (stdGauss d) :=
      Integrable.of_bound (hφ_meas.comp continuous_neg.measurable).aestronglyMeasurable (max M 0)
        (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact le_trans (hφ_bd _) (le_max_left _ _))
    have hsym : ∫ w, φ (-w) ∂stdGauss d = ∫ w, φ w ∂stdGauss d := by
      let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
      have hm := MeasureTheory.integral_map (μ := stdGauss d) eNeg.continuous.measurable.aemeasurable
        (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact hint_p.aestronglyMeasurable) (f := φ)
      rw [stdGauss_map_linearIsometryEquiv eNeg] at hm; exact hm.symm
    rw [integral_add (hint_p.const_mul _) (hint_m.const_mul _), integral_const_mul, integral_const_mul, hsym]; ring
  · -- `I0 = true`: `T = ouTransportMap (gradSignDensity P f a)`, exact pushforward!
    have hT_ou : ∀ x, T x = ouTransportMap (gradSignDensity P f a) x := fun x => by
      dsimp [T, coupledGauss]; simp [hp8, hI0]
    have hinner : ∀ w, ∫ u, Φ (w, u) ∂unif01 =
        ((1 + gradSignP P f a w) / 2) * φ (T w) + ((1 - gradSignP P f a w) / 2) * φ (T (-w)) := fun w => by
      dsimp [Φ]; simp only [hI0, ↓reduceIte]
      have hint_b : ∀ b : Bool, Integrable (fun u : ℝ =>
          φ (T ((if u ≤ (1 + signProb P a w b) / 2 then (1 : ℝ) else -1) • w))) unif01 := fun b =>
        Integrable.of_bound
          (meas_comp_eq (meas_comp_eq hφ_meas hT_meas (fun _ => rfl))
            (meas_smul (meas_ite (measurableSet_le measurable_id measurable_const) measurable_const measurable_const)
              measurable_const) (fun _ => rfl)).aestronglyMeasurable
          (max M 0)
          (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact le_trans (hφ_bd _) (le_max_left _ _))
      rw [integral_add ((hint_b true).const_mul _) ((hint_b false).const_mul _),
        integral_const_mul, integral_const_mul,
        hunif_sign w _ (by linarith [(signProb_bounds P a w true).1]) (by linarith [(signProb_bounds P a w true).2]),
        hunif_sign w _ (by linarith [(signProb_bounds P a w false).1]) (by linarith [(signProb_bounds P a w false).2])]
      have hmean_p : f (radProj P.G (gradX P a w)) * signProb P a w true +
          (1 - f (radProj P.G (gradX P a w))) * signProb P a w false = gradSignP P f a w := by
        rw [hsp_raw w true, hsp_raw w false, hSP_eq w]
        unfold gradY radExt; simp only [↓reduceIte, Bool.false_eq_true, zero_div, mul_zero, add_zero]
        ring
      have halg : f (radProj P.G (gradX P a w)) * ((1 + signProb P a w true) / 2 * φ (T w) +
            (1 - (1 + signProb P a w true) / 2) * φ (T (-w))) +
          (1 - f (radProj P.G (gradX P a w))) * ((1 + signProb P a w false) / 2 * φ (T w) +
            (1 - (1 + signProb P a w false) / 2) * φ (T (-w))) =
          ((1 + (f (radProj P.G (gradX P a w)) * signProb P a w true +
            (1 - f (radProj P.G (gradX P a w))) * signProb P a w false)) / 2) * φ (T w) +
          ((1 - (f (radProj P.G (gradX P a w)) * signProb P a w true +
            (1 - f (radProj P.G (gradX P a w))) * signProb P a w false)) / 2) * φ (T (-w)) := by ring
      rw [halg, hmean_p]
    simp_rw [hinner]
    have hP_m : Measurable (gradSignP P f a) := by
      have hc : Continuous (gradSignP P f a) := by
        unfold gradSignP gradSignG
        have hd : Continuous (fun w => radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) :=
          ((continuous_radExt hf hG0 hG1).comp (continuous_gradX P a)).sub
            (continuous_radPenalty.comp (continuous_gradX P a))
        exact continuous_const.min (continuous_const.max
          (((continuous_const.min (continuous_const.max hd)).mul (continuous_gradChi P)).div_const (P.L ^ 50)))
      exact hc.measurable
    have hφT_m : Measurable (fun w => φ (T w)) := meas_comp_eq hφ_meas hT_meas (fun _ => rfl)
    have hint_1 : Integrable (fun w => ((1 + gradSignP P f a w) / 2) * φ (T w)) (stdGauss d) :=
      Integrable.of_bound (((hP_m.const_add 1).div_const 2).mul hφT_m).aestronglyMeasurable
        (max M 0) (Filter.Eventually.of_forall fun w => by
          have hb := gradSignP_bounds P f a w
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by linarith)]
          exact le_trans (mul_le_of_le_one_left (abs_nonneg _) (by linarith)) (le_trans (hφ_bd _) (le_max_left _ _)))
    have hint_2 : Integrable (fun w => ((1 - gradSignP P f a w) / 2) * φ (T (-w))) (stdGauss d) :=
      Integrable.of_bound (((hP_m.const_sub 1).div_const 2).mul
        (meas_comp_eq hφT_m continuous_neg.measurable (fun _ => rfl))).aestronglyMeasurable
        (max M 0) (Filter.Eventually.of_forall fun w => by
          have hb := gradSignP_bounds P f a w
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by linarith)]
          exact le_trans (mul_le_of_le_one_left (abs_nonneg _) (by linarith)) (le_trans (hφ_bd _) (le_max_left _ _)))
    have hint_2m : Integrable (fun w => ((1 - gradSignP P f a (-w)) / 2) * φ (T w)) (stdGauss d) :=
      Integrable.of_bound ((((meas_comp_eq hP_m continuous_neg.measurable (fun _ => rfl)).const_sub 1).div_const 2).mul
        hφT_m).aestronglyMeasurable
        (max M 0) (Filter.Eventually.of_forall fun w => by
          have hb := gradSignP_bounds P f a (-w)
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by linarith)]
          exact le_trans (mul_le_of_le_one_left (abs_nonneg _) (by linarith)) (le_trans (hφ_bd _) (le_max_left _ _)))
    have hsym2 : ∫ w, ((1 - gradSignP P f a w) / 2) * φ (T (-w)) ∂stdGauss d =
        ∫ w, ((1 - gradSignP P f a (-w)) / 2) * φ (T w) ∂stdGauss d := by
      let eNeg : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := LinearIsometryEquiv.neg ℝ
      have hm := MeasureTheory.integral_map (μ := stdGauss d) eNeg.continuous.measurable.aemeasurable
        (by rw [stdGauss_map_linearIsometryEquiv eNeg]; exact hint_2m.aestronglyMeasurable)
        (f := fun w => ((1 - gradSignP P f a (-w)) / 2) * φ (T w))
      rw [stdGauss_map_linearIsometryEquiv eNeg] at hm
      rw [hm]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => by simp [eNeg])
    rw [integral_add hint_1 hint_2, hsym2, ← integral_add hint_1 hint_2m]
    have hcomb : ∀ w, ((1 + gradSignP P f a w) / 2) * φ (T w) + ((1 - gradSignP P f a (-w)) / 2) * φ (T w) =
        φ (ouTransportMap (gradSignDensity P f a) w) * gradSignDensity P f a w := fun w => by
      rw [hT_ou w]; unfold gradSignDensity; ring
    simp_rw [hcomb]
    exact integral_ouTransportMap_eq hOU hφ_meas hφ_bd

private lemma signStepKernel_step_coup_le8 (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hH_gn : ‖cutoffHGrad P f a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 →
      ‖scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ 10 * fineA P * P.L)
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) (k : ℕ) (τ : Transcript d 1) :
    ‖((signStepKernel P).output (a, k) τ).1 - cutoffH1Grad P f a.1 a.2.1 a.2.2 -
      gradBg P • coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
        ((signStepKernel P).output (a, k) τ).2.2‖ ≤ 3 * gradBg P := by
  set I0 := decide (majHalf P < k)
  have hG0 := P.hG0; have hBg := gradBg_pos P
  have hratio := signStepKernel_ratio_le P hL20
  have hH1_gn : ‖cutoffH1Grad P f a.1 a.2.1 a.2.2‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    unfold cutoffH1Grad
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact le_trans (div_le_div_of_nonneg_right hH_gn hG0.le) hratio
  have hBc1_gn : ‖(P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact le_trans (div_le_div_of_nonneg_right hBc_gn hG0.le) hratio
  have hP1_gn : ‖(P.G)⁻¹ • scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact le_trans (div_le_div_of_nonneg_right (le_trans (hP_gn hp8) (by linarith [mul_pos (fineA_pos P) P.L_pos])) hG0.le) hratio
  let Jfun : StepCoin d → Bool → ℝ := fun c b =>
    if I0 then (if c.2.1 0 ≤ (1 + signProb P a (c.1 0) b) / 2 then (1 : ℝ) else -1)
    else (if c.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)
  let baseVec : EuclideanSpace ℝ (Fin d) :=
    if I0 then scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 else cutoffBcGrad P a.1 a.2.1 a.2.2
  have hbase_gn : ‖(P.G)⁻¹ • baseVec‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    dsimp [baseVec]; split_ifs; exact hP1_gn; exact hBc1_gn
  have hout : (signStepKernel P).output (a, k) τ =
      ((P.G)⁻¹ • baseVec + gradBg P • (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0),
       I0, Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0) := by
    rw [signStepKernel_output_eq]; unfold signStepNext
    simp only [Bool.false_eq_true, ↓reduceIte, hp8, Jfun, baseVec, I0]
  have hOU := gradSignDensity_isOUDensity P hf a
  rw [hout]
  set v := Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0
  have hsp : ((P.G)⁻¹ • baseVec + gradBg P • v) - cutoffH1Grad P f a.1 a.2.1 a.2.2 -
      gradBg P • coupledGauss P f a I0 v =
      ((P.G)⁻¹ • baseVec - cutoffH1Grad P f a.1 a.2.1 a.2.2) + gradBg P • (v - coupledGauss P f a I0 v) := by
    module
  rw [hsp]
  have hdisp : ‖v - coupledGauss P f a I0 v‖ ≤ Real.pi / 2 := by
    unfold coupledGauss
    split_ifs
    · rw [norm_sub_rev]; exact ouTransportMap_disp hOU v
    · rw [sub_self, norm_zero]; positivity
  have h1 : ‖(P.G)⁻¹ • baseVec - cutoffH1Grad P f a.1 a.2.1 a.2.2‖ ≤ (2 / 10 : ℝ) * gradBg P := by
    linarith only [norm_sub_le ((P.G)⁻¹ • baseVec) (cutoffH1Grad P f a.1 a.2.1 a.2.2), hbase_gn, hH1_gn]
  have h2 : ‖gradBg P • (v - coupledGauss P f a I0 v)‖ ≤ (Real.pi / 2) * gradBg P := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hBg, mul_comm]
    exact mul_le_mul_of_nonneg_right hdisp hBg.le
  have hpi : Real.pi / 2 ≤ 2 := by linarith [Real.pi_le_four]
  have htri := norm_add_le ((P.G)⁻¹ • baseVec - cutoffH1Grad P f a.1 a.2.1 a.2.2)
    (gradBg P • (v - coupledGauss P f a I0 v))
  nlinarith only [htri, h1, h2, hpi, hBg]

private lemma signStepKernel_step_mean_le8 (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ))
    (hBc_gn : ‖cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 →
      ‖scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ 10 * fineA P * P.L)
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) (k : ℕ) :
    ∫ τ, ((signStepKernel P).output (a, k) τ).1 ∂canMeasure ((signStepKernel P).toBM (a, k)) f =
      if decide (majHalf P < k) then
        (P.G)⁻¹ • scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 +
          (P.G)⁻¹ • (fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
            gradChi P w) • w ∂stdGauss d)
      else (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 := by
  set μ := canMeasure ((signStepKernel P).toBM (a, k)) f
  set I0 := decide (majHalf P < k)
  have hG0 := P.hG0; have hG1 := P.hG1; have hBg := gradBg_pos P
  have hratio := signStepKernel_ratio_le P hL20
  have ⟨_, _, hSP_eq⟩ := gradY_and_signP_exact P hf hL20 hA hp8
  have hsp_raw := signStepKernel_signProb_raw P hf hL20 hA hp8
  have hBc1_gn : ‖(P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact le_trans (div_le_div_of_nonneg_right hBc_gn hG0.le) hratio
  have hP1_gn : ‖(P.G)⁻¹ • scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact le_trans (div_le_div_of_nonneg_right (le_trans (hP_gn hp8) (by linarith [mul_pos (fineA_pos P) P.L_pos])) hG0.le) hratio
  let Jfun : StepCoin d → Bool → ℝ := fun c b =>
    if I0 then (if c.2.1 0 ≤ (1 + signProb P a (c.1 0) b) / 2 then (1 : ℝ) else -1)
    else (if c.2.1 0 ≤ 1 / 2 then (1 : ℝ) else -1)
  let baseVec : EuclideanSpace ℝ (Fin d) :=
    if I0 then scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 else cutoffBcGrad P a.1 a.2.1 a.2.2
  have hbase_gn : ‖(P.G)⁻¹ • baseVec‖ ≤ (1 / 10 : ℝ) * gradBg P := by
    dsimp [baseVec]; split_ifs; exact hP1_gn; exact hBc1_gn
  have hout : ∀ τ : Transcript d 1,
      (signStepKernel P).output (a, k) τ =
        ((P.G)⁻¹ • baseVec + gradBg P • (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0),
         I0, Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0) := fun τ => by
    rw [signStepKernel_output_eq]; unfold signStepNext
    simp only [Bool.false_eq_true, ↓reduceIte, hp8, Jfun, baseVec, I0]
  have hJ_abs : ∀ c b, |Jfun c b| = 1 := fun c b => by dsimp [Jfun]; split_ifs <;> norm_num
  have hcoord : ∀ i : Fin d,
      inner ℝ (∫ τ, ((signStepKernel P).output (a, k) τ).1 ∂μ) (EuclideanSpace.single i (1 : ℝ)) =
      inner ℝ (if I0 then
        (P.G)⁻¹ • scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 +
          (P.G)⁻¹ • (fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
            gradChi P w) • w ∂stdGauss d)
      else (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2) (EuclideanSpace.single i (1 : ℝ)) := fun i => by
    let ei := EuclideanSpace.single i (1 : ℝ)
    have hlaw_w := signStepKernel_law_w P hf a k
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hm0 : Measurable (fun τ : Transcript d 1 => (τ 0).1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply 0)))
    have hDz_int : Integrable (fun τ : Transcript d 1 => ((signStepKernel P).output (a, k) τ).1) μ := by
      have hm : Measurable (fun τ : Transcript d 1 => ((signStepKernel P).output (a, k) τ).1) :=
        measurable_fst.comp ((signStepKernel P).measurable_output_at (a, k))
      have hdom : Integrable (fun τ : Transcript d 1 => gradBg P * (1 + ‖(τ 0).1.1 0‖)) μ := by
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => gradBg P * (1 + ‖w‖)) (stdGauss d) :=
          ((integrable_const (1 : ℝ)).add ((stdGauss_integrable_norm_pow d 1).congr
            (Filter.Eventually.of_forall fun w => by simp))).const_mul (gradBg P)
        have hlaw_w' : μ.map (fun τ : Transcript d 1 => (τ 0).1.1 0) = stdGauss d := hlaw_w
        rw [← hlaw_w'] at h1
        exact (MeasureTheory.integrable_map_measure h1.aestronglyMeasurable hm0.aemeasurable).mp h1
      refine Integrable.mono' hdom hm.aestronglyMeasurable (Filter.Eventually.of_forall fun τ => ?_)
      rw [hout τ]
      have hv : ‖gradBg P • (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0)‖ = gradBg P * ‖(τ 0).1.1 0‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hBg, hJ_abs, one_mul]
      have htri := norm_add_le ((P.G)⁻¹ • baseVec) (gradBg P • (Jfun (τ 0).1 (τ 0).2 • (τ 0).1.1 0))
      nlinarith only [htri, hbase_gn, hv, hBg]
    have hcomm := (((innerSL ℝ).flip ei).integral_comp_comm hDz_int).symm
    change inner ℝ (∫ τ, ((signStepKernel P).output (a, k) τ).1 ∂μ) ei =
      ∫ τ, inner ℝ ((signStepKernel P).output (a, k) τ).1 ei ∂μ at hcomm
    rw [hcomm]
    have hinner_out : ∀ τ : Transcript d 1,
        inner ℝ ((signStepKernel P).output (a, k) τ).1 ei =
          inner ℝ ((P.G)⁻¹ • baseVec) ei +
            gradBg P * (Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei) := fun τ => by
      rw [hout τ, inner_add_left]; congr 1; rw [real_inner_smul_left, real_inner_smul_left]
    simp_rw [hinner_out]
    have hJ_meas : Measurable (Function.uncurry Jfun) := by
      have hu : Measurable (fun p : StepCoin d × Bool => p.1.2.1 0) :=
        (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp measurable_fst))
      have hw : Measurable (fun p : StepCoin d × Bool => p.1.1 0) :=
        (measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst)
      have hsp0 : Measurable (fun p : StepCoin d × Bool => signProb P a (p.1.1 0) p.2) := by
        have heq : (fun p : StepCoin d × Bool => signProb P a (p.1.1 0) p.2) =
            fun p => if p.2 = true then signProb P a (p.1.1 0) true else signProb P a (p.1.1 0) false :=
          funext fun p => by cases p.2 <;> simp
        rw [heq]
        exact Measurable.ite (measurable_snd (measurableSet_singleton true))
          ((continuous_signProb_at P a true).measurable.comp hw)
          ((continuous_signProb_at P a false).measurable.comp hw)
      have hsp : Measurable (fun p : StepCoin d × Bool => (1 + signProb P a (p.1.1 0) p.2) / 2) :=
        (hsp0.const_add 1).div_const 2
      dsimp [Function.uncurry, Jfun]; split_ifs
      · exact Measurable.ite (measurableSet_le hu hsp) measurable_const measurable_const
      · exact Measurable.ite (measurableSet_le hu measurable_const) measurable_const measurable_const
    have hJw_int_μ : Integrable (fun τ : Transcript d 1 => Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei) μ := by
      have h1 := ((innerSL ℝ).flip ei).integrable_comp hDz_int
      have h2 : (fun τ : Transcript d 1 => Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei) =
          fun τ => (gradBg P)⁻¹ * (inner ℝ ((signStepKernel P).output (a, k) τ).1 ei - inner ℝ ((P.G)⁻¹ • baseVec) ei) := funext fun τ => by
        rw [hinner_out τ]; field_simp [hBg.ne']; ring
      rw [h2]; exact (h1.sub (integrable_const _)).const_mul _
    rw [integral_add (integrable_const _) (hJw_int_μ.const_mul _), integral_const, probReal_univ, one_smul, integral_const_mul]
    have hJw_val : ∫ τ, Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei ∂μ =
        if I0 then ∫ w, gradSignP P f a w * inner ℝ w ei ∂stdGauss d else 0 := by
      rw [integral_canMeasure_eq _ hf]
      have hint_base : Integrable (fun τ : Transcript d 1 =>
          canDensity ((signStepKernel P).toBM (a, k)) f τ * (Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei))
          (baseMeasure d 1) := by
        let e : Transcript d 1 ≃ᵐ StepCoin d × Bool :=
          MeasurableEquiv.piUnique (fun _ : Fin 1 => StepCoin d × Bool)
        have hmp : MeasurePreserving e (baseMeasure d 1)
            ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
          MeasureTheory.measurePreserving_piUnique
            (fun _ : Fin 1 => (stepCoinLaw d).prod (Measure.count : Measure Bool))
        have hdom_prod : Integrable (fun p : StepCoin d × Bool => ‖p.1.1 0‖ * ‖ei‖)
            ((stepCoinLaw d).prod (Measure.count : Measure Bool)) := by
          have h1 : Integrable (fun c : StepCoin d => ‖c.1 0‖ * ‖ei‖) (stepCoinLaw d) := by
            have hg : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ * ‖ei‖) (stdGauss d) :=
              ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)).mul_const _
            rw [← stepCoinLaw_map_gauss_zero d] at hg
            exact (MeasureTheory.integrable_map_measure hg.aestronglyMeasurable
              ((measurable_pi_apply 0).comp measurable_fst).aemeasurable).mp hg
          exact h1.comp_fst (Measure.count : Measure Bool)
        have hdom_base : Integrable (fun τ : Transcript d 1 => ‖(τ 0).1.1 0‖ * ‖ei‖) (baseMeasure d 1) :=
          (hmp.integrable_comp_emb e.measurableEmbedding).mpr hdom_prod
        have hm_integrand : Measurable (fun τ : Transcript d 1 =>
            canDensity ((signStepKernel P).toBM (a, k)) f τ * (Jfun (τ 0).1 (τ 0).2 * inner ℝ ((τ 0).1.1 0) ei)) :=
          (canDensity_measurable _ hf).mul
            ((hJ_meas.comp (measurable_pi_apply 0)).mul (((innerSL ℝ).flip ei).continuous.measurable.comp hm0))
        refine Integrable.mono' hdom_base hm_integrand.aestronglyMeasurable (Filter.Eventually.of_forall fun τ => ?_)
        rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg (canDensity_nonneg _ hf τ), hJ_abs, one_mul]
        calc canDensity _ f τ * |inner ℝ ((τ 0).1.1 0) ei|
            ≤ 1 * (‖(τ 0).1.1 0‖ * ‖ei‖) :=
              mul_le_mul (canDensity_le_one _ hf τ) (abs_real_inner_le_norm _ _) (abs_nonneg _) zero_le_one
          _ = ‖(τ 0).1.1 0‖ * ‖ei‖ := one_mul _
      rw [integral_baseMeasure_one _ hint_base]
      have hsum_bool : ∀ c : StepCoin d,
          canDensity ((signStepKernel P).toBM (a, k)) f (fun _ => (c, true)) * (Jfun c true * inner ℝ (c.1 0) ei) +
          canDensity ((signStepKernel P).toBM (a, k)) f (fun _ => (c, false)) * (Jfun c false * inner ℝ (c.1 0) ei) =
          f (radProj P.G (gradX P a (c.1 0))) * (Jfun c true * inner ℝ (c.1 0) ei) +
          (1 - f (radProj P.G (gradX P a (c.1 0)))) * (Jfun c false * inner ℝ (c.1 0) ei) := fun c => by
        have h0 : ∀ b : Bool, takeTranscript (0 : ℕ) (by omega : 0 ≤ 1) (fun _ : Fin 1 => (c, b)) = Fin.elim0 :=
          fun _ => funext fun j => Fin.elim0 j
        have hch : ((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c = radProj P.G (gradX P a (c.1 0)) := by
          dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine, signStepKernel, StateMachine.runState]; simp [hp8]
        simp [canDensity, machineAction, bernFactor, h0, hch]
      simp_rw [hsum_bool]
      let Ψ : EuclideanSpace ℝ (Fin d) × ℝ → ℝ := fun p =>
        (f (radProj P.G (gradX P a p.1)) *
          (if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
           else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) +
        (1 - f (radProj P.G (gradX P a p.1))) *
          (if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
           else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1))) * inner ℝ p.1 ei
      have heq_Ψ : (fun c : StepCoin d =>
          f (radProj P.G (gradX P a (c.1 0))) * (Jfun c true * inner ℝ (c.1 0) ei) +
          (1 - f (radProj P.G (gradX P a (c.1 0)))) * (Jfun c false * inner ℝ (c.1 0) ei)) =
          fun c => Ψ (c.1 0, c.2.1 0) := funext fun c => by dsimp [Ψ, Jfun]; ring
      rw [heq_Ψ]
      have hΨ_meas : Measurable Ψ := by
        have hf_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ => f (radProj P.G (gradX P a p.1))) :=
          hf.1.comp (continuous_radProj.measurable.comp ((continuous_gradX P a).measurable.comp measurable_fst))
        have hjb : ∀ b : Bool, Measurable (fun p : EuclideanSpace ℝ (Fin d) × ℝ =>
            if I0 then (if p.2 ≤ (1 + signProb P a p.1 b) / 2 then (1 : ℝ) else -1)
            else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) := fun b => by
          split_ifs
          · exact Measurable.ite (measurableSet_le measurable_snd
              ((((continuous_signProb_at P a b).measurable.comp measurable_fst).const_add 1).div_const 2))
              measurable_const measurable_const
          · exact Measurable.ite (measurableSet_le measurable_snd measurable_const) measurable_const measurable_const
        exact ((hf_m.mul (hjb true)).add ((hf_m.const_sub 1).mul (hjb false))).mul
          (((innerSL ℝ).flip ei).continuous.measurable.comp measurable_fst)
      rw [integral_stepCoinLaw_gauss_unif hΨ_meas]
      have hΨ_int : Integrable Ψ ((stdGauss d).prod unif01) := by
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ * ‖ei‖) (stdGauss d) :=
          ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)).mul_const _
        refine Integrable.mono' (h1.comp_fst unif01) hΨ_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun p => ?_)
        have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (gradX P a p.1))
        rw [Real.norm_eq_abs]; dsimp [Ψ]; rw [abs_mul]
        have hcoeff : |f (radProj P.G (gradX P a p.1)) *
            (if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
             else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)) +
          (1 - f (radProj P.G (gradX P a p.1))) *
            (if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
             else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1))| ≤ 1 := by
          have htri := abs_add_le
            (f (radProj P.G (gradX P a p.1)) *
              (if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
               else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)))
            ((1 - f (radProj P.G (gradX P a p.1))) *
              (if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
               else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)))
          have h1' : |if I0 then (if p.2 ≤ (1 + signProb P a p.1 true) / 2 then (1 : ℝ) else -1)
              else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)| = 1 := by split_ifs <;> norm_num
          have h2' : |if I0 then (if p.2 ≤ (1 + signProb P a p.1 false) / 2 then (1 : ℝ) else -1)
              else (if p.2 ≤ 1 / 2 then (1 : ℝ) else -1)| = 1 := by split_ifs <;> norm_num
          rw [abs_mul, abs_mul, abs_of_nonneg hfb.1,
            abs_of_nonneg (show 0 ≤ 1 - f (radProj P.G (gradX P a p.1)) by linarith [hfb.2]), h1', h2'] at htri
          linarith
        calc _ ≤ 1 * (‖p.1‖ * ‖ei‖) := mul_le_mul hcoeff (abs_real_inner_le_norm p.1 ei) (abs_nonneg _) zero_le_one
          _ = ‖p.1‖ * ‖ei‖ := one_mul _
      rw [MeasureTheory.integral_prod Ψ hΨ_int]
      have hunif_J : ∀ (q : ℝ), 0 ≤ q → q ≤ 1 →
          ∫ u, (if u ≤ q then (1 : ℝ) else -1) ∂unif01 = 2 * q - 1 := fun q hq0 hq1 => by
        have hrew : (fun u : ℝ => if u ≤ q then (1 : ℝ) else -1) =
            fun u => 2 * (if binBit q u then (1 : ℝ) else 0) - 1 := funext fun u => by
          unfold binBit; by_cases h : u ≤ q <;> simp [h]; norm_num
        have hbi : Integrable (fun u : ℝ => if binBit q u then (1 : ℝ) else 0) unif01 :=
          Integrable.of_bound ((Measurable.ite ((measurable_binBit.comp (measurable_const.prodMk measurable_id))
            (measurableSet_singleton true)) measurable_const measurable_const)).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun u => by split_ifs <;> simp)
        rw [hrew, integral_sub (hbi.const_mul 2) (integrable_const 1), integral_const_mul,
          integral_unif01_binBit hq0 hq1, integral_const, probReal_univ, one_smul]
      cases hI0 : I0
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have h0 : ∀ w, ∫ u, Ψ (w, u) ∂unif01 = 0 := fun w => by
          dsimp [Ψ]; simp only [hI0, Bool.false_eq_true, ↓reduceIte]
          have hint_u : Integrable (fun u : ℝ => if u ≤ (1 / 2 : ℝ) then (1 : ℝ) else -1) unif01 :=
            Integrable.of_bound (Measurable.ite (measurableSet_le measurable_id measurable_const)
              measurable_const measurable_const).aestronglyMeasurable 1
              (Filter.Eventually.of_forall fun u => by split_ifs <;> norm_num)
          rw [integral_mul_const, integral_add (hint_u.const_mul _) (hint_u.const_mul _),
            integral_const_mul, integral_const_mul, hunif_J (1 / 2) (by norm_num) (by norm_num)]
          ring
        simp_rw [h0]; simp
      · simp only [↓reduceIte]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        dsimp [Ψ]; simp only [hI0, ↓reduceIte]
        have hint_b : ∀ b : Bool, Integrable (fun u : ℝ =>
            if u ≤ (1 + signProb P a w b) / 2 then (1 : ℝ) else -1) unif01 := fun b =>
          Integrable.of_bound (Measurable.ite (measurableSet_le measurable_id measurable_const)
            measurable_const measurable_const).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun u => by split_ifs <;> norm_num)
        rw [integral_mul_const, integral_add ((hint_b true).const_mul _) ((hint_b false).const_mul _),
          integral_const_mul, integral_const_mul,
          hunif_J _ (by linarith [(signProb_bounds P a w true).1]) (by linarith [(signProb_bounds P a w true).2]),
          hunif_J _ (by linarith [(signProb_bounds P a w false).1]) (by linarith [(signProb_bounds P a w false).2])]
        have hmean_p : f (radProj P.G (gradX P a w)) * signProb P a w true +
            (1 - f (radProj P.G (gradX P a w))) * signProb P a w false = gradSignP P f a w := by
          rw [hsp_raw w true, hsp_raw w false, hSP_eq w]
          unfold gradY radExt; simp only [↓reduceIte, Bool.false_eq_true, zero_div, mul_zero, add_zero]; ring
        have h21 : ∀ s : ℝ, 2 * ((1 + s) / 2) - 1 = s := fun s => by ring
        rw [h21, h21, hmean_p]
    rw [hJw_val, show EuclideanSpace.single i (1 : ℝ) = ei from rfl]
    cases hI0 : I0
    · simp only [baseVec, hI0, Bool.false_eq_true, ↓reduceIte, mul_zero, add_zero]
    · simp only [baseVec, hI0, ↓reduceIte, inner_add_left]
      congr 1
      have hvec_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) • w) (stdGauss d) := by
        have hm : Measurable (fun w => ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) • w) :=
          ((((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
            (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable)).mul
            (continuous_gradChi P).measurable).smul measurable_id
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => 10 * P.L * ‖w‖) (stdGauss d) :=
          ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)).const_mul _
        refine Integrable.mono' h1 hm.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
        rw [norm_smul, Real.norm_eq_abs]
        have hSP := hSP_eq w
        have hbd := gradSignP_bounds P f a w
        have hdiff_nn : 0 ≤ (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w := by
          have := hbd.1; rw [hSP, div_nonneg_iff] at this
          rcases this with ⟨h1', _⟩ | ⟨_, h2'⟩
          · exact h1'
          · exact absurd h2' (not_le.mpr (pow_pos P.L_pos 50))
        have hdiff_le : (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w ≤ 10 * P.L := by
          have hdiff_eq : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) =
              radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) := by unfold radExt; ring
          have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a w))
          have hrad_le := (gradY_and_signP_exact P hf hL20 hA hp8).1 w
          rw [hdiff_eq]
          calc radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) * gradChi P w
              ≤ radScale P.G (gradX P a w) * 1 * gradChi P w :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hfb.2 (radScale_pos P.G _).le) (gradChi_bounds P w).1
            _ = radScale P.G (gradX P a w) * gradChi P w := by ring
            _ ≤ 10 * P.L := hrad_le
        rw [abs_of_nonneg hdiff_nn]
        exact mul_le_mul_of_nonneg_right hdiff_le (norm_nonneg w)
      have hcomm2 := (((innerSL ℝ).flip ei).integral_comp_comm hvec_int).symm
      change inner ℝ (∫ w, _ ∂stdGauss d) ei = ∫ w, inner ℝ (((radExt f P.G (gradX P a w) -
        radPenalty P.G (gradX P a w)) * gradChi P w) • w) ei ∂stdGauss d at hcomm2
      rw [real_inner_smul_left, real_inner_smul_left, hcomm2, ← integral_const_mul, ← integral_const_mul,
        ← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      change gradBg P * (gradSignP P f a w * inner ℝ w ei) =
        P.G⁻¹ * (fineA P * inner ℝ (((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) • w) ei)
      rw [hSP_eq w, real_inner_smul_left]
      unfold gradBg
      field_simp [hG0.ne', (pow_pos P.L_pos 50).ne']
  ext i
  have hi := hcoord i
  simpa only [EuclideanSpace.inner_single_right, conj_trivial, one_mul] using hi

private lemma signStepKernel_step_cost_le8 (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {a : GradIn d}
    (hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8) (k : ℕ) :
    ∫ τ, (signStepKernel P).activeCost (a, k) f τ ∂canMeasure ((signStepKernel P).toBM (a, k)) f ≤
      scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1 := by
  have hG0 := P.hG0; have hG1 := P.hG1
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hcost_eq : ∀ τ : Transcript d 1,
      (signStepKernel P).activeCost (a, k) f τ =
        f (radProj P.G (gradX P a ((τ 0).1.1 0))) - ⨅ x : UnitBall d, f x.1 := fun τ => by
    unfold HaltingKernel.activeCost; rw [Fin.sum_univ_one]
    dsimp [HaltingKernel.stateAt, HaltingKernel.toBM, signStepKernel, StateMachine.toBinarizedMachine,
      StateMachine.runState, machineAction]; simp [hp8]
  simp_rw [hcost_eq]
  have hmeas_g : Measurable (Function.uncurry fun (c : StepCoin d) (_ : Bool) =>
      f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) :=
    (hf.1.comp (continuous_radProj.measurable.comp ((continuous_gradX P a).measurable.comp
      ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_fst))))).sub_const _
  rw [integral_canMeasure_one ((signStepKernel P).toBM (a, k)) hf
    (g := fun c _ => f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) hmeas_g (C := 1) (fun c _ => by
    have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a (c.1 0)))
    have hinf : 0 ≤ ⨅ x : UnitBall d, f x.1 :=
      haveI : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
      le_ciInf fun x => (hf.2.2 x.1 x.2).1
    rw [abs_of_nonneg (sub_nonneg.mpr (ciInf_le hbdd ⟨_, radProj_mem_unitBall hG0 hG1 _⟩))]; linarith)]
  have hsimp : ∀ c : StepCoin d,
      f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c) *
        (f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) +
      (1 - f (((signStepKernel P).toBM (a, k)).choose 0 Fin.elim0 c)) *
        (f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1) =
      f (radProj P.G (gradX P a (c.1 0))) - ⨅ x : UnitBall d, f x.1 := fun c => by ring
  simp_rw [hsimp]
  have hm_w : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
      f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) :=
    (hf.1.comp (continuous_radProj.measurable.comp (continuous_gradX P a).measurable)).sub measurable_const
  have hmp0 : Measurable (fun c : StepCoin d => c.1 0) := (measurable_pi_apply 0).comp measurable_fst
  have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d) hmp0.aemeasurable
    (by rw [stepCoinLaw_map_gauss_zero d]; exact hm_w.aestronglyMeasurable)
    (f := fun w => f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1)
  rw [stepCoinLaw_map_gauss_zero d] at hmap; rw [← hmap]
  have hint_f : Integrable (fun w => f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) (stdGauss d) :=
    Integrable.of_bound hm_w.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
      have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a w))
      have hinf : 0 ≤ ⨅ x : UnitBall d, f x.1 :=
        haveI : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
        le_ciInf fun x => (hf.2.2 x.1 x.2).1
      rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr (ciInf_le hbdd ⟨_, radProj_mem_unitBall hG0 hG1 _⟩))]; linarith)
  have hint_e : Integrable (fun w => radExt f P.G (gradX P a w) - ⨅ x : UnitBall d, f x.1) (stdGauss d) := by
    have hpg : HasPolyGrowth (fun w => radExt f P.G (gradX P a w)) :=
      hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P))
        (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le)
          (mul_nonneg (matOpNorm_nonneg a.2.1) (fineSigma_pos P).le)) fun w₁ w₂ => by
        calc |radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)|
            ≤ (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := radExt_lipschitz hf hG0 hG1 _ _
          _ ≤ (10 / radDelta P.G) * (matOpNorm a.2.1 * fineSigma P * ‖w₁ - w₂‖) := by
              refine mul_le_mul_of_nonneg_left ?_ (div_nonneg (by norm_num) (radDelta_pos hG0).le)
              unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
              have := norm_matApply_le a.2.1 (fineSigma P • (w₁ - w₂))
              rwa [norm_smul, Real.norm_eq_abs, abs_of_pos (fineSigma_pos P), ← mul_assoc] at this
          _ = _ := by ring
    exact (by simpa using integrable_hasPolyGrowth_shift hpg 0 : Integrable _ (stdGauss d)).sub (integrable_const _)
  calc ∫ w, (f (radProj P.G (gradX P a w)) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d
      ≤ ∫ w, (radExt f P.G (gradX P a w) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d :=
        integral_mono hint_f hint_e fun w => sub_le_sub_right (f_radProj_le_radExt hf hG0 hG1 _) _
    _ = scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1 := by
        rw [integral_sub (hint_e.add (integrable_const (⨅ x : UnitBall d, f x.1)) |>.congr
            (Filter.Eventually.of_forall fun w => by dsimp only [Pi.add_apply]; ring))
          (integrable_const _), integral_const, probReal_univ, one_smul]; rfl

private lemma signStepKernel_step_law (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ)) (k : ℕ)
    {φ : EuclideanSpace ℝ (Fin d) → ℝ} (hφ_meas : Measurable φ) (hφ_ex : ∃ M : ℝ, ∀ x, |φ x| ≤ M) :
    ∫ τ, φ (coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
      ((signStepKernel P).output (a, k) τ).2.2) ∂canMeasure ((signStepKernel P).toBM (a, k)) f =
      ∫ x, φ x ∂stdGauss d := by
  by_cases hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8
  · exact signStepKernel_step_law_le8 P hf hL20 hA hp8 k hφ_meas hφ_ex
  · have hout : ∀ τ : Transcript d 1,
        (signStepKernel P).output (a, k) τ =
          ((P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 + gradBg P • (τ 0).1.1 0, false, (τ 0).1.1 0) := fun τ => by
      rw [signStepKernel_output_eq]; unfold signStepNext; simp only [Bool.false_eq_true, ↓reduceIte, hp8]
    have hrew : ∀ τ, coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
        ((signStepKernel P).output (a, k) τ).2.2 = (τ 0).1.1 0 := fun τ => by
      rw [hout τ]; unfold coupledGauss; simp [hp8]
    simp_rw [hrew]
    have hm0 : Measurable (fun τ : Transcript d 1 => (τ 0).1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply 0)))
    have hlaw_w := signStepKernel_law_w P hf a k
    have hmap := MeasureTheory.integral_map (μ := canMeasure ((signStepKernel P).toBM (a, k)) f) hm0.aemeasurable
      (by rw [hlaw_w]; exact hφ_meas.aestronglyMeasurable) (f := φ)
    rw [hlaw_w] at hmap; exact hmap.symm

private lemma signStepKernel_step_coup (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hH_gn : ‖cutoffHGrad P f a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 →
      ‖scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ 10 * fineA P * P.L)
    (k : ℕ) (τ : Transcript d 1) :
    ‖((signStepKernel P).output (a, k) τ).1 - cutoffH1Grad P f a.1 a.2.1 a.2.2 -
      gradBg P • coupledGauss P f a ((signStepKernel P).output (a, k) τ).2.1
        ((signStepKernel P).output (a, k) τ).2.2‖ ≤ 3 * gradBg P := by
  by_cases hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8
  · exact signStepKernel_step_coup_le8 P hf hL20 hH_gn hBc_gn hP_gn hp8 k τ
  · have hBg := gradBg_pos P
    have hout : (signStepKernel P).output (a, k) τ =
        ((P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 + gradBg P • (τ 0).1.1 0, false, (τ 0).1.1 0) := by
      rw [signStepKernel_output_eq]; unfold signStepNext; simp only [Bool.false_eq_true, ↓reduceIte, hp8]
    rw [hout]; unfold coupledGauss; simp only [hp8, false_and, ↓reduceIte]
    have hH_eq : cutoffH1Grad P f a.1 a.2.1 a.2.2 = (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 := by
      unfold cutoffH1Grad cutoffHGrad; simp [hp8]
    rw [hH_eq]
    have hz : ((P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 + gradBg P • (τ 0).1.1 0) -
        (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 - gradBg P • (τ 0).1.1 0 = 0 := by abel
    rw [hz, norm_zero]; positivity

private lemma signStepKernel_step_mean (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ))
    (hBc_gn : ‖cutoffBcGrad P a.1 a.2.1 a.2.2‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 →
      ‖scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2‖ ≤ 10 * fineA P * P.L) (k : ℕ) :
    ∫ τ, ((signStepKernel P).output (a, k) τ).1 ∂canMeasure ((signStepKernel P).toBM (a, k)) f =
      if scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 then
        if decide (majHalf P < k) then
          (P.G)⁻¹ • scaledPGrad P a.1 a.2.1 (fineSigma P) a.2.2 +
            (P.G)⁻¹ • (fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
              gradChi P w) • w ∂stdGauss d)
        else (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2
      else (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 := by
  by_cases hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8
  · simp only [hp8, ↓reduceIte]; exact signStepKernel_step_mean_le8 P hf hL20 hA hBc_gn hP_gn hp8 k
  · simp only [hp8, ↓reduceIte]
    have hlaw_w := signStepKernel_law_w P hf a k
    set μ := canMeasure ((signStepKernel P).toBM (a, k)) f
    have hout : ∀ τ : Transcript d 1,
        (signStepKernel P).output (a, k) τ =
          ((P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 + gradBg P • (τ 0).1.1 0, false, (τ 0).1.1 0) := fun τ => by
      rw [signStepKernel_output_eq]; unfold signStepNext; simp only [Bool.false_eq_true, ↓reduceIte, hp8]
    have hm0 : Measurable (fun τ : Transcript d 1 => (τ 0).1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply 0)))
    have hw_int : Integrable (fun τ : Transcript d 1 => (τ 0).1.1 0) μ := by
      have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => w) (stdGauss d) :=
        Integrable.mono' ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp))
          continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl)
      rw [← hlaw_w] at h1
      exact (MeasureTheory.integrable_map_measure h1.aestronglyMeasurable hm0.aemeasurable).mp h1
    have hw_zero : ∫ τ, (τ 0).1.1 0 ∂μ = 0 := by
      have hmap := MeasureTheory.integral_map (μ := μ) hm0.aemeasurable
        (by rw [hlaw_w]; exact continuous_id.aestronglyMeasurable) (f := fun w : EuclideanSpace ℝ (Fin d) => w)
      rw [hlaw_w] at hmap; rw [← hmap]; exact stdGauss_integral_id_eq_zero d
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hrew : ∀ τ, ((signStepKernel P).output (a, k) τ).1 =
        (P.G)⁻¹ • cutoffBcGrad P a.1 a.2.1 a.2.2 + gradBg P • (τ 0).1.1 0 := fun τ => by rw [hout τ]
    simp_rw [hrew]
    have hsm : Integrable (fun τ : Transcript d 1 => gradBg P • (τ 0).1.1 0) μ := hw_int.smul (gradBg P)
    rw [integral_add (integrable_const _) hsm, integral_const, probReal_univ, one_smul,
      integral_smul, hw_zero, smul_zero, add_zero]

private lemma signStepKernel_step_cost (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) (k : ℕ) :
    ∫ τ, (signStepKernel P).activeCost (a, k) f τ ∂canMeasure ((signStepKernel P).toBM (a, k)) f ≤
      if scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8 then
        scaledF P f a.1 a.2.1 (fineSigma P) a.2.2 - ⨅ x : UnitBall d, f x.1
      else 1 := by
  by_cases hp8 : scaledP P a.1 a.2.1 (fineSigma P) a.2.2 ≤ 8
  · simp only [hp8, ↓reduceIte]; exact signStepKernel_step_cost_le8 P hf hp8 k
  · simp only [hp8, ↓reduceIte]
    set μ := canMeasure ((signStepKernel P).toBM (a, k)) f
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    calc ∫ τ, (signStepKernel P).activeCost (a, k) f τ ∂μ
        ≤ ∫ _τ, (1 : ℝ) ∂μ := integral_mono_of_nonneg
          (Filter.Eventually.of_forall fun τ => (signStepKernel P).activeCost_nonneg _ hf τ)
          (integrable_const 1) (Filter.Eventually.of_forall fun τ => by
            simpa using (signStepKernel P).activeCost_le_budget (a, k) hf τ)
      _ = 1 := by rw [integral_const, probReal_univ, one_smul]

private lemma gradEstKernel_pure_out (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (a : GradIn d) {Φ : GradOut d → ℝ} (hΦ : Measurable Φ)
    (hM : ∃ M : ℝ, ∀ y, |Φ y| ≤ M) :
    ∫ τ, Φ ((gradEstKernel P).output a τ) ∂canMeasure ((gradEstKernel P).toBM a) f =
      ∫ τ, Φ (((majKernel P).comp (signStepKernel P)).output (a, 0) τ)
        ∂canMeasure (((majKernel P).comp (signStepKernel P)).toBM (a, 0)) f := by
  rcases hM with ⟨M, hM⟩
  let Kms := (majKernel P).comp (signStepKernel P)
  have h1 := HaltingKernel.integral_comp_out
    (HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ))) (measurable_id.prodMk measurable_const))
    Kms a hf hΦ (C := M) hM
  have : IsProbabilityMeasure (canMeasure ((HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ)))
      (measurable_id.prodMk measurable_const)).toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have hconst : ∀ τ₁ : Transcript d 0,
      (∫ τ₂, Φ (Kms.output ((HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ)))
        (measurable_id.prodMk measurable_const)).output a τ₁) τ₂)
        ∂canMeasure (Kms.toBM ((HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ)))
          (measurable_id.prodMk measurable_const)).output a τ₁)) f) =
      ∫ τ₂, Φ (Kms.output (a, 0) τ₂) ∂canMeasure (Kms.toBM (a, 0)) f := fun _ => rfl
  simp_rw [hconst] at h1
  rw [integral_const, probReal_univ, one_smul] at h1
  exact h1

private lemma majKernel_preserves_a (P : StageParams d) (a : GradIn d)
    (τ₁ : Transcript d (1 * majM0 P)) : ((majKernel P).output (a, 0) τ₁).1 = a := by
  have hgen : ∀ (n : ℕ) (p : GradIn d × ℕ) (τ : Transcript d (1 * n)),
      ((iterKernel (majStepKernel P) n).output p τ).1 = p.1 := by
    intro n; induction n with
    | zero => intro p _; rfl
    | succ n ih =>
        intro p τ
        obtain ⟨k1, hk1_mem, _⟩ := (iterKernel (majStepKernel P) n).existsUnique_haltEvent p
          (takeTranscript (1 * n) (Nat.le_add_right _ _) τ)
        change (((iterKernel (majStepKernel P) n).comp (majStepKernel P)).output p τ).1 = p.1
        rw [HaltingKernel.comp_output_of_haltEvent _ _ p τ k1 hk1_mem]
        rw [majStepKernel_output_fst]
        let τ1 : Transcript d (1 * n) := fun i =>
          if h : i.1 < k1.1 then τ ⟨i.1, by have := k1.2; omega⟩ else (((fun _ => 0), (fun _ => 0), 0), false)
        have hst_eq : (iterKernel (majStepKernel P) n).sm.runState ((iterKernel (majStepKernel P) n).init p) τ1 =
            (iterKernel (majStepKernel P) n).sm.runState ((iterKernel (majStepKernel P) n).init p)
              (takeTranscript k1.1 (by have := k1.2; omega) τ) := by
          have htk : takeTranscript k1.1 (Nat.le_of_lt_succ k1.2) τ1 =
              takeTranscript k1.1 (by have := k1.2; omega) τ := by
            funext i; dsimp [takeTranscript, τ1]; simp [i.2]
          have hdone : (iterKernel (majStepKernel P) n).isDone
              ((iterKernel (majStepKernel P) n).stateAt p k1.1 (Nat.le_of_lt_succ k1.2) τ1) = true := by
            dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk1_mem.2
          have := (iterKernel (majStepKernel P) n).stateAt_eq_of_isDone p τ1 (Nat.le_of_lt_succ k1.2) le_rfl hdone
          dsimp [HaltingKernel.stateAt] at this
          have htk_id : takeTranscript (1 * n) le_rfl τ1 = τ1 := rfl
          rw [← htk_id, this, htk]
        rw [← hst_eq]; exact ih p τ1
  exact hgen (majM0 P) (a, 0) τ₁

private lemma gradEstKernel_law (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {a : GradIn d}
    (hA : matOpNorm a.2.1 ≤ 2 / Real.sqrt (d : ℝ)) :
    (canMeasure ((gradEstKernel P).toBM a) f).map
      (fun τ => coupledGauss P f a ((gradEstKernel P).output a τ).2.1
        ((gradEstKernel P).output a τ).2.2) = stdGauss d := by
  set μ := canMeasure ((gradEstKernel P).toBM a) f
  set out := (gradEstKernel P).output a
  let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  have hZ₀_meas : Measurable Z₀ :=
    (measurable_coupledGauss_at P hf a).comp ((gradEstKernel P).measurable_output_at a)
  have hpres_maj := majKernel_preserves_a P a
  ext s hs
  rw [Measure.map_apply hZ₀_meas hs]
  let Φ : GradOut d → ℝ := fun y => s.indicator (fun _ => (1 : ℝ)) (coupledGauss P f a y.2.1 y.2.2)
  have hΦ_meas : Measurable Φ :=
    (measurable_const.indicator hs).comp (measurable_coupledGauss_at P hf a)
  have hΦ_bd : ∀ y, |Φ y| ≤ 1 := fun y => by
    dsimp [Φ]; by_cases h : coupledGauss P f a y.2.1 y.2.2 ∈ s <;> simp [Set.indicator, h]
  have hL : (μ (Z₀ ⁻¹' s)).toReal = ∫ τ, Φ (out τ) ∂μ := by
    have hi := integral_indicator_const (μ := μ) (1 : ℝ) (hZ₀_meas hs)
    have heq : (Z₀ ⁻¹' s).indicator (fun _ : Transcript d (gradEstBudget P) => (1 : ℝ)) =
        fun τ => Φ (out τ) := funext fun τ => by
      dsimp [Φ, Z₀]; by_cases h : coupledGauss P f a (out τ).2.1 (out τ).2.2 ∈ s <;> simp [Set.indicator, h]
    rw [heq] at hi; simpa [Measure.real] using hi.symm
  have hint_eq : ∫ τ, Φ (out τ) ∂μ = ∫ x, s.indicator (fun _ => (1 : ℝ)) x ∂stdGauss d := by
    rw [gradEstKernel_pure_out P hf a hΦ_meas ⟨1, hΦ_bd⟩,
      HaltingKernel.integral_comp_out (majKernel P) (signStepKernel P) (a, 0) hf hΦ_meas (C := 1) hΦ_bd]
    have : IsProbabilityMeasure (canMeasure ((majKernel P).toBM (a, 0)) f) := isProbabilityMeasure_canMeasure _ hf
    have hcongr : ∀ τ₁, (∫ τ₂, Φ ((signStepKernel P).output ((majKernel P).output (a, 0) τ₁) τ₂)
        ∂canMeasure ((signStepKernel P).toBM ((majKernel P).output (a, 0) τ₁)) f) =
        ∫ x, s.indicator (fun _ => (1 : ℝ)) x ∂stdGauss d := fun τ₁ => by
      set o1 := (majKernel P).output (a, 0) τ₁
      have ho1 : o1 = (a, o1.2) := Prod.ext (hpres_maj τ₁) rfl
      rw [ho1]
      exact signStepKernel_step_law P hf hL20 hA o1.2 (measurable_const.indicator hs) ⟨1, fun x => by
        by_cases h : x ∈ s <;> simp [Set.indicator, h]⟩
    simp_rw [hcongr]
    rw [integral_const, probReal_univ, one_smul]
  have hR : (stdGauss d s).toReal = ∫ x, s.indicator (fun _ => (1 : ℝ)) x ∂stdGauss d := by
    have hi := integral_indicator_const (μ := stdGauss d) (1 : ℝ) hs
    simpa [Measure.real] using hi.symm
  have hreal : (μ (Z₀ ⁻¹' s)).toReal = (stdGauss d s).toReal := by rw [hL, hint_eq, hR]
  exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp hreal

private lemma comp_output_exists {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {B₁ B₂ : ℕ} (K₁ : HaltingKernel d B₁ α β) (K₂ : HaltingKernel d B₂ β γ)
    (x : α) (τ : Transcript d (B₁ + B₂)) :
    ∃ (τ₁ : Transcript d B₁) (τ₂ : Transcript d B₂),
      (K₁.comp K₂).output x τ = K₂.output (K₁.output x τ₁) τ₂ := by
  obtain ⟨k1, hk1_mem, _⟩ := K₁.existsUnique_haltEvent x (takeTranscript B₁ (Nat.le_add_right _ _) τ)
  let τ₁ : Transcript d B₁ := fun i =>
    if h : i.1 < k1.1 then τ ⟨i.1, by have := k1.2; omega⟩ else (((fun _ => 0), (fun _ => 0), 0), false)
  let τ₂ : Transcript d B₂ := sliceTranscript k1.1 B₂ (by have := k1.2; omega) τ
  refine ⟨τ₁, τ₂, ?_⟩
  rw [HaltingKernel.comp_output_of_haltEvent K₁ K₂ x τ k1 hk1_mem]
  have htk : takeTranscript k1.1 (Nat.le_of_lt_succ k1.2) τ₁ = takeTranscript k1.1 (by have := k1.2; omega) τ := by
    funext i; dsimp [takeTranscript, τ₁]; simp [i.2]
  have hdone : K₁.isDone (K₁.stateAt x k1.1 (Nat.le_of_lt_succ k1.2) τ₁) = true := by
    dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk1_mem.2
  have hst := K₁.stateAt_eq_of_isDone x τ₁ (Nat.le_of_lt_succ k1.2) le_rfl hdone
  dsimp [HaltingKernel.stateAt] at hst
  have htk_id : takeTranscript B₁ le_rfl τ₁ = τ₁ := rfl
  unfold HaltingKernel.output
  rw [← htk_id, hst, htk]

private lemma gradEstKernel_coup (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {m z : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ}
    (hH_gn : ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * fineA P * P.L)
    (τ : Transcript d (gradEstBudget P)) :
    let a : GradIn d := (m, A, z)
    let out := (gradEstKernel P).output a
    ‖(out τ).1 - cutoffH1Grad P f m A z -
      gradBg P • coupledGauss P f a (out τ).2.1 (out τ).2.2‖ ≤ 3 * gradBg P := by
  intro a out
  let Kpure := HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ))) (measurable_id.prodMk measurable_const)
  let Kms := (majKernel P).comp (signStepKernel P)
  obtain ⟨τp, τms, h1⟩ := comp_output_exists Kpure Kms a τ
  have h0 : Kpure.output a τp = (a, 0) := rfl
  obtain ⟨τ₁, τ₂, h2⟩ := comp_output_exists (majKernel P) (signStepKernel P) (a, 0) τms
  have ho1 : (majKernel P).output (a, 0) τ₁ = (a, ((majKernel P).output (a, 0) τ₁).2) :=
    Prod.ext (majKernel_preserves_a P a τ₁) rfl
  have hout_eq : out τ = (signStepKernel P).output (a, ((majKernel P).output (a, 0) τ₁).2) τ₂ := by
    have h3 : out τ = Kms.output (a, 0) τms := by
      have : out τ = (Kpure.comp Kms).output a τ := rfl
      rw [this, h1, h0]
    rw [h3, h2, ho1]
  rw [hout_eq]
  exact signStepKernel_step_coup P hf hL20 (a := a) hH_gn hBc_gn hP_gn _ τ₂

private lemma gradEstKernel_bias_le8_trunc (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL2 : 2 ≤ P.L) {m z : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : matOpNorm A ≤ 2 / Real.sqrt (d : ℝ))
    (hp8 : scaledP P m A (fineSigma P) z ≤ 8) :
    let a : GradIn d := (m, A, z)
    let gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
      gradChi P w) • w ∂stdGauss d
    ‖scaledUGrad P f m A (fineSigma P) z - gU_trunc‖ ≤
      fineA P * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by
  intro a gU_trunc
  have hG0 := P.hG0; have hG1 := P.hG1; have hδ0 := radDelta_pos hG0; have hσ0 := fineSigma_pos P
  have htail := gradTail_integral_le P hL2
  -- Pointwise bound `radExt - radPenalty ≤ (50 / δ) * (1 + ‖w‖)` on `p ≤ 8`:
  have hcent2 := norm_center_le_two_of_scaledP_le_eight P m A (fineSigma P) z hp8
  have hA2 : matOpNorm A ≤ 2 := by
    have hs1 : (1 : ℝ) ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) (Nat.cast_nonneg _)]; norm_num; exact P.hd
    calc matOpNorm A ≤ 2 / Real.sqrt (d : ℝ) := hA
      _ ≤ 2 / 1 := div_le_div_of_nonneg_left (by norm_num) zero_lt_one hs1
      _ = 2 := div_one 2
  have hU_pt : ∀ w, 0 ≤ radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) ∧
      radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := fun w => by
    have hdiff_eq : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) =
        radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) := by unfold radExt; ring
    have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a w))
    refine ⟨by rw [hdiff_eq]; exact mul_nonneg (radScale_pos P.G _).le hfb.1, ?_⟩
    have hXn : ‖gradX P a w‖ ≤ 2 + 2 * ‖w‖ := by
      have heq : gradX P a w = (m + matApply A (P.R • z)) + matApply A (fineSigma P • w) := by
        unfold gradX; rw [matApply_add, add_assoc]
      rw [heq]
      have h1 : ‖matApply A (fineSigma P • w)‖ ≤ 2 * ‖w‖ := by
        calc ‖matApply A (fineSigma P • w)‖ ≤ matOpNorm A * (fineSigma P * ‖w‖) := by
              have := norm_matApply_le A (fineSigma P • w)
              rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0] at this
          _ ≤ 2 * (1 * ‖w‖) := mul_le_mul hA2 (mul_le_mul_of_nonneg_right (fineSigma_le_one P) (norm_nonneg w)) (by positivity) (by norm_num)
          _ = 2 * ‖w‖ := by ring
      linarith only [norm_add_le (m + matApply A (P.R • z)) (matApply A (fineSigma P • w)), hcent2, h1]
    have hrad_le : radScale P.G (gradX P a w) ≤ 4 * (1 + ‖w‖) := by
      unfold radScale; refine max_le (by linarith [norm_nonneg w]) ?_
      calc ‖gradX P a w‖ / radBase P.G ≤ (2 + 2 * ‖w‖) / (1 / 2) :=
            div_le_div₀ (by positivity) hXn (by norm_num) (radBase_ge_half hG1)
        _ = 4 * (1 + ‖w‖) := by ring
    have hδ_le : radDelta P.G ≤ 1 := by unfold radDelta; linarith
    have h4 : 4 * (1 + ‖w‖) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := by
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      rw [le_div_iff₀ hδ0]; linarith
    rw [hdiff_eq]
    exact le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le hfb.2) (le_trans hrad_le h4)
  -- Truncation error (B): `‖scaledUGrad - gU_trunc‖ ≤ fineA * (800 / δ) * exp(-L²/4)`
  set gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
    gradChi P w) • w ∂stdGauss d
  have hU_grad_err : ‖scaledUGrad P f m A (fineSigma P) z - gU_trunc‖ ≤
      fineA P * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by
    have hpg_u : HasPolyGrowth (fun w => radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) :=
      ⟨((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
        (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable),
        50 / radDelta P.G, 1, by positivity, fun w => by
          rw [abs_of_nonneg (hU_pt w).1, pow_one]; exact (hU_pt w).2⟩
    have hint_F : Integrable (fun w : EuclideanSpace ℝ (Fin d) => radExt f P.G (gradX P a w) • w) (stdGauss d) := by
      have hpg : HasPolyGrowth (fun w => radExt f P.G (gradX P a w)) :=
        hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm A * fineSigma P))
          (mul_nonneg (div_nonneg (by norm_num) hδ0.le) (mul_nonneg (matOpNorm_nonneg A) hσ0.le)) fun w₁ w₂ => by
          calc |radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)|
              ≤ (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := radExt_lipschitz hf hG0 hG1 _ _
            _ ≤ (10 / radDelta P.G) * (matOpNorm A * fineSigma P * ‖w₁ - w₂‖) := by
                refine mul_le_mul_of_nonneg_left ?_ (by positivity)
                unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                have := norm_matApply_le A (fineSigma P • (w₁ - w₂))
                rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0, ← mul_assoc] at this
            _ = _ := by ring
      simpa using integrable_hasPolyGrowth_smul_id hpg 0
    have hint_P : Integrable (fun w : EuclideanSpace ℝ (Fin d) => radPenalty P.G (gradX P a w) • w) (stdGauss d) := by
      have hpg : HasPolyGrowth (fun w => radPenalty P.G (gradX P a w)) :=
        hasPolyGrowth_of_lipschitz (K := (4 / radDelta P.G) * (matOpNorm A * fineSigma P))
          (mul_nonneg (div_nonneg (by norm_num) hδ0.le) (mul_nonneg (matOpNorm_nonneg A) hσ0.le)) fun w₁ w₂ => by
          have hp0 := radPenalty_lipschitz hG0 hG1 (gradX P a w₁) (gradX P a w₂)
          have hle : 2 / (radBase P.G * radDelta P.G) ≤ 4 / radDelta P.G := by
            rw [div_le_div_iff₀ (mul_pos (radBase_pos hG1) hδ0) hδ0]; nlinarith [radBase_ge_half hG1, hδ0]
          calc |radPenalty P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₂)|
              ≤ (4 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := le_trans hp0 (mul_le_mul_of_nonneg_right hle (norm_nonneg _))
            _ ≤ (4 / radDelta P.G) * (matOpNorm A * fineSigma P * ‖w₁ - w₂‖) := by
                refine mul_le_mul_of_nonneg_left ?_ (by positivity)
                unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                have := norm_matApply_le A (fineSigma P • (w₁ - w₂))
                rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0, ← mul_assoc] at this
            _ = _ := by ring
      simpa using integrable_hasPolyGrowth_smul_id hpg 0
    have hint_U : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) • w) (stdGauss d) := by
      simpa using integrable_hasPolyGrowth_smul_id hpg_u 0
    have hint_Ut : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) • w) (stdGauss d) :=
      Integrable.mono' hint_U.norm
        (((((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
          (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable)).mul
          (continuous_gradChi P).measurable).smul measurable_id).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul,
            abs_of_nonneg (hU_pt w).1, abs_of_nonneg (gradChi_bounds P w).1]
          exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (hU_pt w).1 (gradChi_bounds P w).2) (norm_nonneg w))
    have hU_eq : scaledUGrad P f m A (fineSigma P) z - gU_trunc =
        fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)) • w ∂stdGauss d := by
      unfold scaledUGrad scaledFGrad scaledPGrad
      rw [div_fineSigma_eq_fineA P, ← smul_sub, ← smul_sub]
      change fineA P • ((∫ w, radExt f P.G (gradX P a w) • w ∂stdGauss d) -
          (∫ w, radPenalty P.G (gradX P a w) • w ∂stdGauss d) -
        ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) • w ∂stdGauss d) = _
      rw [← integral_sub hint_F hint_P]
      have hsub_u : (fun w => radExt f P.G (gradX P a w) • w - radPenalty P.G (gradX P a w) • w) =
          fun w => (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) • w := funext fun w => (sub_smul _ _ _).symm
      rw [hsub_u, ← integral_sub hint_U hint_Ut]
      congr 1; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp only; rw [← sub_smul]; congr 1; ring
    rw [hU_eq, norm_smul, Real.norm_eq_abs, abs_of_pos (fineA_pos P)]
    have hint_tail : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (1 + ‖w‖) ^ 2 * (1 - gradChi P w)) (stdGauss d) :=
      Integrable.mono' (integrable_pow_one_add_norm d 2)
        ((((continuous_const.add continuous_norm).pow 2).mul (continuous_const.sub (continuous_gradChi P))).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _), abs_of_nonneg (by linarith [(gradChi_bounds P w).2])]
          exact mul_le_of_le_one_right (sq_nonneg _) (by linarith [(gradChi_bounds P w).1]))
    have hint_diff : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)) • w) (stdGauss d) :=
      (hint_U.sub hint_Ut).congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.sub_apply]; rw [← sub_smul]; congr 1; ring)
    have hnorm_int : ‖∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)) • w ∂stdGauss d‖ ≤
        (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by
      calc _ ≤ ∫ w, ‖((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)) • w‖ ∂stdGauss d :=
            norm_integral_le_integral_norm _
        _ ≤ ∫ w, (50 / radDelta P.G) * ((1 + ‖w‖) ^ 2 * (1 - gradChi P w)) ∂stdGauss d := by
            refine integral_mono hint_diff.norm (hint_tail.const_mul _) fun w => ?_
            rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hU_pt w).1,
              abs_of_nonneg (by linarith [(gradChi_bounds P w).2])]
            have h1 := (hU_pt w).2
            have h2 : ‖w‖ ≤ 1 + ‖w‖ := by linarith
            have h3 : 0 ≤ 1 - gradChi P w := by linarith [(gradChi_bounds P w).2]
            calc (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w) * ‖w‖
                ≤ ((50 / radDelta P.G) * (1 + ‖w‖)) * (1 - gradChi P w) * (1 + ‖w‖) :=
                  mul_le_mul (mul_le_mul_of_nonneg_right h1 h3) h2 (norm_nonneg w) (by positivity)
              _ = (50 / radDelta P.G) * ((1 + ‖w‖) ^ 2 * (1 - gradChi P w)) := by ring
        _ = (50 / radDelta P.G) * ∫ w, (1 + ‖w‖) ^ 2 * (1 - gradChi P w) ∂stdGauss d := integral_const_mul _ _
        _ ≤ (50 / radDelta P.G) * (16 * Real.exp (-P.L ^ 2 / 4)) := mul_le_mul_of_nonneg_left htail (by positivity)
        _ = (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by ring
    calc fineA P * ‖∫ w, _ ∂stdGauss d‖ ≤ fineA P * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4)) :=
          mul_le_mul_of_nonneg_left hnorm_int (fineA_pos P).le
      _ = fineA P * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by ring
  exact hU_grad_err

private lemma gradEstKernel_bias_le8_maj (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {m z : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : matOpNorm A ≤ 2 / Real.sqrt (d : ℝ))
    (hp8 : scaledP P m A (fineSigma P) z ≤ 8) :
    let a : GradIn d := (m, A, z)
    let s0 := scaledF P f m A (fineSigma P) z - cutoffBc P m A z
    |majPoly (majHalf P) (majTrialProb P f a) - blendW0 P s0| ≤
      (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) +
        4 * Real.exp (-P.L ^ 4 / 40000) := by
  intro a s0_arg
  have hG0 := P.hG0; have hG1 := P.hG1; have hδ0 := radDelta_pos hG0; have hσ0 := fineSigma_pos P
  have hL2 : 2 ≤ P.L := by linarith
  have htail := gradTail_integral_le P hL2
  have hcent2 := norm_center_le_two_of_scaledP_le_eight P m A (fineSigma P) z hp8
  have hA2 : matOpNorm A ≤ 2 := by
    have hs1 : (1 : ℝ) ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) (Nat.cast_nonneg _)]; norm_num; exact P.hd
    calc matOpNorm A ≤ 2 / Real.sqrt (d : ℝ) := hA
      _ ≤ 2 / 1 := div_le_div_of_nonneg_left (by norm_num) zero_lt_one hs1
      _ = 2 := div_one 2
  have hU_pt : ∀ w, 0 ≤ radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) ∧
      radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := fun w => by
    have hdiff_eq : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) =
        radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) := by unfold radExt; ring
    have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a w))
    refine ⟨by rw [hdiff_eq]; exact mul_nonneg (radScale_pos P.G _).le hfb.1, ?_⟩
    have hXn : ‖gradX P a w‖ ≤ 2 + 2 * ‖w‖ := by
      have heq : gradX P a w = (m + matApply A (P.R • z)) + matApply A (fineSigma P • w) := by
        unfold gradX; rw [matApply_add, add_assoc]
      rw [heq]
      have h1 : ‖matApply A (fineSigma P • w)‖ ≤ 2 * ‖w‖ := by
        calc ‖matApply A (fineSigma P • w)‖ ≤ matOpNorm A * (fineSigma P * ‖w‖) := by
              have := norm_matApply_le A (fineSigma P • w)
              rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0] at this
          _ ≤ 2 * (1 * ‖w‖) := mul_le_mul hA2 (mul_le_mul_of_nonneg_right (fineSigma_le_one P) (norm_nonneg w)) (by positivity) (by norm_num)
          _ = 2 * ‖w‖ := by ring
      linarith only [norm_add_le (m + matApply A (P.R • z)) (matApply A (fineSigma P • w)), hcent2, h1]
    have hrad_le : radScale P.G (gradX P a w) ≤ 4 * (1 + ‖w‖) := by
      unfold radScale; refine max_le (by linarith [norm_nonneg w]) ?_
      calc ‖gradX P a w‖ / radBase P.G ≤ (2 + 2 * ‖w‖) / (1 / 2) :=
            div_le_div₀ (by positivity) hXn (by norm_num) (radBase_ge_half hG1)
        _ = 4 * (1 + ‖w‖) := by ring
    have hδ_le : radDelta P.G ≤ 1 := by unfold radDelta; linarith
    have h4 : 4 * (1 + ‖w‖) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := by
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      rw [le_div_iff₀ hδ0]; linarith
    rw [hdiff_eq]
    exact le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le hfb.2) (le_trans hrad_le h4)
  set s0 := scaledF P f m A (fineSigma P) z - cutoffBc P m A z
  set q0 := 1 / 2 + s0 / (2 * majScale P)
  have hBc_range : -6 ≤ cutoffBc P m A z ∧ cutoffBc P m A z ≤ 12 := by
    have ⟨hQl, hQu⟩ := cutoffQ_bounds P m A z
    have hpc_nn := cutoffPc_nonneg P m A z
    have hpc_le := le_trans (cutoffPc_le_scaledP P m A z) hp8
    have hgap : (1 / 2 : ℝ) * cutoffEll P * cutoffKp P ^ 2 ≤ 1 := by
      unfold cutoffEll cutoffKp
      have ha0 := (fineA_pos P).ne'; have hL0 := P.L_pos.ne'
      have hL6 : (50 : ℝ) ≤ P.L ^ 6 := by
        have : (20 : ℝ) ^ 2 ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL20 2
        have : P.L ^ 2 ≤ P.L ^ 6 := pow_le_pow_right₀ P.L_ge_one (by omega)
        linarith
      have heq : (1 / 2 : ℝ) * (fineA P ^ 2 * P.L ^ 8)⁻¹ * (10 * fineA P * P.L) ^ 2 = 50 / P.L ^ 6 := by
        field_simp [ha0, hL0]; ring
      rw [heq, div_le_one (pow_pos P.L_pos 6)]; exact hL6
    unfold cutoffBc; constructor <;> linarith
  have hs0_bd : |s0| ≤ majScale P := by
    have hF_nn : 0 ≤ scaledF P f m A (fineSigma P) z :=
      le_trans (radMin_bounds hf hG0 hG1).1 (le_trans (by linarith [scaledP_nonneg P m A (fineSigma P) z])
        (scaledU_bounds P hf m A (fineSigma P) z).2.2)
    have hF_le10 : scaledF P f m A (fineSigma P) z ≤ 10 := by
      have ⟨_, hU_le, _⟩ := scaledU_bounds P hf m A (fineSigma P) z
      have hδ_le : radDelta P.G ≤ 1 / 100 := by unfold radDelta; linarith
      have hU_def : scaledU P f m A (fineSigma P) z = scaledF P f m A (fineSigma P) z - scaledP P m A (fineSigma P) z := rfl
      nlinarith [scaledP_nonneg P m A (fineSigma P) z]
    have hM_ge : (100 : ℝ) ≤ majScale P := by unfold majScale; linarith
    exact abs_le.mpr ⟨by dsimp [s0]; linarith, by dsimp [s0]; linarith⟩
  -- On `p ≤ 8` and `GoodFrame`, `majProb`'s clamp is inactive!
  have hmajProb_raw : ∀ w b, majProb P a w b =
      1 / 2 + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z) / (2 * majScale P) := fun w b => by
    unfold majProb
    have ⟨hY0, hY10⟩ := (gradY_and_signP_exact (a := a) P hf hL20 hA hp8).2.1 w b
    have hp_nn := scaledP_nonneg P m A (fineSigma P) z
    have hM := majScale_pos P
    have hlo : -majScale P ≤ scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z := by
      unfold majScale; linarith [hBc_range.2]
    have hhi : scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z ≤ majScale P := by
      unfold majScale; linarith [hBc_range.1]
    have h0 : 0 ≤ 1 / 2 + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z) / (2 * majScale P) := by
      rw [show (1 / 2 : ℝ) + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z) / (2 * majScale P) =
        (majScale P + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z)) / (2 * majScale P) by
        field_simp [hM.ne']]
      exact div_nonneg (by linarith) (by positivity)
    have h1 : 1 / 2 + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z) / (2 * majScale P) ≤ 1 := by
      rw [show (1 / 2 : ℝ) + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z) / (2 * majScale P) =
        (majScale P + (scaledP P m A (fineSigma P) z + gradY P a w b - cutoffBc P m A z)) / (2 * majScale P) by
        field_simp [hM.ne'], div_le_one (by positivity)]
      linarith
    rw [min_eq_right h1, max_eq_right h0]
  have hq_diff : |majTrialProb P f a - q0| ≤ (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P) := by
    have hM := majScale_pos P
    have hq_rew : majTrialProb P f a = 1 / 2 + (scaledP P m A (fineSigma P) z +
        (∫ w, (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w ∂stdGauss d) -
        cutoffBc P m A z) / (2 * majScale P) := by
      unfold majTrialProb
      simp_rw [hmajProb_raw]
      have hpt : ∀ w, f (radProj P.G (gradX P a w)) *
            (1 / 2 + (scaledP P m A (fineSigma P) z + gradY P a w true - cutoffBc P m A z) / (2 * majScale P)) +
          (1 - f (radProj P.G (gradX P a w))) *
            (1 / 2 + (scaledP P m A (fineSigma P) z + gradY P a w false - cutoffBc P m A z) / (2 * majScale P)) =
          (1 / 2 + (scaledP P m A (fineSigma P) z - cutoffBc P m A z) / (2 * majScale P)) +
          ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) / (2 * majScale P) := fun w => by
        unfold gradY radExt; simp only [↓reduceIte, Bool.false_eq_true]; ring
      simp_rw [hpt]
      have hint_g : Integrable (fun w => (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) (stdGauss d) :=
        Integrable.of_bound ((((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
          (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable)).mul
          (continuous_gradChi P).measurable).aestronglyMeasurable (10 * P.L) (Filter.Eventually.of_forall fun w => by
          have hdiff_eq : radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w) =
              radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) := by unfold radExt; ring
          have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (gradX P a w))
          rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hU_pt w).1 (gradChi_bounds P w).1), hdiff_eq]
          calc radScale P.G (gradX P a w) * f (radProj P.G (gradX P a w)) * gradChi P w
              ≤ radScale P.G (gradX P a w) * 1 * gradChi P w :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hfb.2 (radScale_pos P.G _).le) (gradChi_bounds P w).1
            _ = radScale P.G (gradX P a w) * gradChi P w := by ring
            _ ≤ 10 * P.L := (gradY_and_signP_exact (a := a) P hf hL20 hA hp8).1 w)
      rw [integral_add (integrable_const _) (hint_g.div_const _), integral_const, probReal_univ, one_smul, integral_div]
      ring
    have hsub : majTrialProb P f a - q0 =
        ((∫ w, (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w ∂stdGauss d) -
          scaledU P f m A (fineSigma P) z) / (2 * majScale P) := by
      rw [hq_rew]; dsimp [q0, s0]; unfold scaledU; ring
    rw [hsub, abs_div, abs_of_pos (by positivity : 0 < 2 * majScale P)]
    refine div_le_div_of_nonneg_right ?_ (by positivity)
    have hU_int : Integrable (fun w => radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) (stdGauss d) :=
      Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (50 / radDelta P.G))
        (((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
          (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hU_pt w).1, pow_one]; exact (hU_pt w).2)
    have hUt_int : Integrable (fun w => (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) (stdGauss d) :=
      Integrable.mono' hU_int
        ((((continuous_radExt hf hG0 hG1).measurable.comp (continuous_gradX P a).measurable).sub
          (continuous_radPenalty.measurable.comp (continuous_gradX P a).measurable)).mul
          (continuous_gradChi P).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hU_pt w).1 (gradChi_bounds P w).1)]
          exact mul_le_of_le_one_right (hU_pt w).1 (gradChi_bounds P w).2)
    have hU_eq_int : scaledU P f m A (fineSigma P) z =
        ∫ w, (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) ∂stdGauss d := by
      unfold scaledU scaledF scaledP
      have hF_i : Integrable (fun w => radExt f P.G (gradX P a w)) (stdGauss d) := by
        have hpg : HasPolyGrowth (fun w => radExt f P.G (gradX P a w)) :=
          hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm A * fineSigma P))
            (mul_nonneg (div_nonneg (by norm_num) hδ0.le) (mul_nonneg (matOpNorm_nonneg A) hσ0.le)) fun w₁ w₂ => by
            calc |radExt f P.G (gradX P a w₁) - radExt f P.G (gradX P a w₂)|
                ≤ (10 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := radExt_lipschitz hf hG0 hG1 _ _
              _ ≤ (10 / radDelta P.G) * (matOpNorm A * fineSigma P * ‖w₁ - w₂‖) := by
                  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
                  unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                  have := norm_matApply_le A (fineSigma P • (w₁ - w₂))
                  rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0, ← mul_assoc] at this
              _ = _ := by ring
        simpa using integrable_hasPolyGrowth_shift hpg 0
      have hP_i : Integrable (fun w => radPenalty P.G (gradX P a w)) (stdGauss d) := by
        have hpg : HasPolyGrowth (fun w => radPenalty P.G (gradX P a w)) :=
          hasPolyGrowth_of_lipschitz (K := (4 / radDelta P.G) * (matOpNorm A * fineSigma P))
            (mul_nonneg (div_nonneg (by norm_num) hδ0.le) (mul_nonneg (matOpNorm_nonneg A) hσ0.le)) fun w₁ w₂ => by
            have hp0 := radPenalty_lipschitz hG0 hG1 (gradX P a w₁) (gradX P a w₂)
            have hle : 2 / (radBase P.G * radDelta P.G) ≤ 4 / radDelta P.G := by
              rw [div_le_div_iff₀ (mul_pos (radBase_pos hG1) hδ0) hδ0]; nlinarith [radBase_ge_half hG1, hδ0]
            calc |radPenalty P.G (gradX P a w₁) - radPenalty P.G (gradX P a w₂)|
                ≤ (4 / radDelta P.G) * ‖gradX P a w₁ - gradX P a w₂‖ := le_trans hp0 (mul_le_mul_of_nonneg_right hle (norm_nonneg _))
              _ ≤ (4 / radDelta P.G) * (matOpNorm A * fineSigma P * ‖w₁ - w₂‖) := by
                  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
                  unfold gradX; rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, ← smul_sub]
                  have := norm_matApply_le A (fineSigma P • (w₁ - w₂))
                  rwa [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0, ← mul_assoc] at this
              _ = _ := by ring
        simpa using integrable_hasPolyGrowth_shift hpg 0
      change (∫ w, radExt f P.G (gradX P a w) ∂stdGauss d) -
          (∫ w, radPenalty P.G (gradX P a w) ∂stdGauss d) = _
      rw [← integral_sub hF_i hP_i]
    rw [hU_eq_int, abs_sub_comm, ← integral_sub hU_int hUt_int]
    have hint_tail : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (1 + ‖w‖) ^ 2 * (1 - gradChi P w)) (stdGauss d) :=
      Integrable.mono' (integrable_pow_one_add_norm d 2)
        ((((continuous_const.add continuous_norm).pow 2).mul (continuous_const.sub (continuous_gradChi P))).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _), abs_of_nonneg (by linarith [(gradChi_bounds P w).2])]
          exact mul_le_of_le_one_right (sq_nonneg _) (by linarith [(gradChi_bounds P w).1]))
    calc |∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) -
            (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) ∂stdGauss d|
        ≤ ∫ w, |(radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)| ∂stdGauss d := by
          have heq : (fun w => (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) -
              (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * gradChi P w) =
              fun w => (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w) :=
            funext fun w => by ring
          rw [heq]; exact abs_integral_le_integral_abs
      _ ≤ ∫ w, (50 / radDelta P.G) * ((1 + ‖w‖) ^ 2 * (1 - gradChi P w)) ∂stdGauss d := by
          refine integral_mono ((hU_int.sub hUt_int).congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.sub_apply]; ring)).abs
            (hint_tail.const_mul _) fun w => ?_
          rw [abs_of_nonneg (mul_nonneg (hU_pt w).1 (by linarith [(gradChi_bounds P w).2]))]
          have h1 := (hU_pt w).2
          have h2 : 1 + ‖w‖ ≤ (1 + ‖w‖) ^ 2 := by nlinarith [norm_nonneg w]
          have h3 : 0 ≤ 1 - gradChi P w := by linarith [(gradChi_bounds P w).2]
          calc (radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) * (1 - gradChi P w)
              ≤ ((50 / radDelta P.G) * (1 + ‖w‖)) * (1 - gradChi P w) := mul_le_mul_of_nonneg_right h1 h3
            _ ≤ ((50 / radDelta P.G) * (1 + ‖w‖) ^ 2) * (1 - gradChi P w) :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 (by positivity)) h3
            _ = (50 / radDelta P.G) * ((1 + ‖w‖) ^ 2 * (1 - gradChi P w)) := by ring
      _ = (50 / radDelta P.G) * ∫ w, (1 + ‖w‖) ^ 2 * (1 - gradChi P w) ∂stdGauss d := integral_const_mul _ _
      _ ≤ (50 / radDelta P.G) * (16 * Real.exp (-P.L ^ 2 / 4)) := mul_le_mul_of_nonneg_left htail (by positivity)
      _ = (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by ring
  -- Lipschitz bound on `majPoly (majHalf P)` on `[0, 1]`: derivative ≤ `majM0 P`!
  have hmajPoly_lip : ∀ x y : ℝ, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 →
      |majPoly (majHalf P) x - majPoly (majHalf P) y| ≤ (majM0 P : ℝ) * |x - y| := by
    have hder_bd : ∀ q ∈ Set.Icc (0 : ℝ) 1,
        |(2 * (majHalf P : ℝ) + 1) * (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) *
          q ^ majHalf P * (1 - q) ^ majHalf P| ≤ (majM0 P : ℝ) := fun q hq => by
      have hq_nn : 0 ≤ q * (1 - q) := mul_nonneg hq.1 (by linarith [hq.2])
      have hq_le : q * (1 - q) ≤ 1 / 4 := by nlinarith [sq_nonneg (q - 1 / 2)]
      have hch_le : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) ≤ (4 : ℝ) ^ majHalf P := by
        have h1 : Nat.choose (2 * majHalf P) (majHalf P) ≤
            ∑ j ∈ Finset.range (2 * majHalf P + 1), Nat.choose (2 * majHalf P) j :=
          Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr (by omega))
        rw [Nat.sum_range_choose] at h1
        have h1r : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) ≤ (2 : ℝ) ^ (2 * majHalf P) := by exact_mod_cast h1
        rwa [pow_mul, show (2 : ℝ) ^ 2 = 4 by norm_num] at h1r
      have hprod1 : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P ≤ 1 := by
        calc _ ≤ (4 : ℝ) ^ majHalf P * (1 / 4 : ℝ) ^ majHalf P :=
              mul_le_mul hch_le (pow_le_pow_left₀ hq_nn hq_le _) (by positivity) (by positivity)
          _ = (4 * (1 / 4 : ℝ)) ^ majHalf P := (mul_pow _ _ _).symm
          _ = 1 := by norm_num
      have hrew : (2 * (majHalf P : ℝ) + 1) * (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) *
          q ^ majHalf P * (1 - q) ^ majHalf P =
          (majM0 P : ℝ) * ((Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P) := by
        unfold majM0; rw [mul_pow]; push_cast; ring
      rw [hrew, abs_of_nonneg (by positivity)]
      exact mul_le_of_le_one_right (Nat.cast_nonneg _) hprod1
    intro x y hx0 hx1 hy0 hy1
    have hord : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ 1 →
        |majPoly (majHalf P) b - majPoly (majHalf P) a| ≤ (majM0 P : ℝ) * (b - a) := fun a b ha0 hab hb1 => by
      rcases eq_or_lt_of_le hab with rfl | hlt
      · simp
      · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (majPoly (majHalf P)) _ hlt
          (fun t _ => (hasDerivAt_majPoly (majHalf P) t).continuousAt.continuousWithinAt)
          (fun t _ => hasDerivAt_majPoly (majHalf P) t)
        have hpos : 0 < b - a := sub_pos.mpr hlt
        have heq : majPoly (majHalf P) b - majPoly (majHalf P) a =
            ((2 * (majHalf P : ℝ) + 1) * (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) *
              c ^ majHalf P * (1 - c) ^ majHalf P) * (b - a) := by
          field_simp [hpos.ne'] at hslope; rw [mul_pow] at hslope; linarith
        rw [heq, abs_mul, abs_of_pos hpos]
        exact mul_le_mul_of_nonneg_right (hder_bd c ⟨by linarith [hc.1], by linarith [hc.2]⟩) hpos.le
    rcases le_total x y with h | h
    · rw [abs_sub_comm, abs_sub_comm x y, abs_of_nonneg (sub_nonneg.mpr h)]
      exact hord x y hx0 h hy1
    · rw [abs_of_nonneg (sub_nonneg.mpr h)]
      exact hord y x hy0 h hx1
  have hq0_bd : 0 ≤ q0 ∧ q0 ≤ 1 := by
    have hM := majScale_pos P
    have ⟨h1, h2⟩ := abs_le.mp hs0_bd
    dsimp [q0]
    rw [show (1 / 2 : ℝ) + s0 / (2 * majScale P) = (majScale P + s0) / (2 * majScale P) by field_simp [hM.ne']]
    exact ⟨div_nonneg (by linarith) (by positivity), (div_le_one (by positivity)).mpr (by linarith)⟩
  have hqM_bd : 0 ≤ majPoly (majHalf P) (majTrialProb P f a) ∧ majPoly (majHalf P) (majTrialProb P f a) ≤ 1 := by
    have ⟨hq0', hq1'⟩ := majTrialProb_bounds P hf a
    have hnn : 0 ≤ majPoly (majHalf P) (majTrialProb P f a) := by
      unfold majPoly
      exact Finset.sum_nonneg fun j _ => mul_nonneg (Nat.cast_nonneg _)
        (mul_nonneg (pow_nonneg hq0' _) (pow_nonneg (by linarith) _))
    have hle1 : majPoly (majHalf P) (majTrialProb P f a) ≤ 1 := by
      unfold majPoly
      have hsub : Finset.Icc (majHalf P + 1) (2 * majHalf P + 1) ⊆ Finset.range (2 * majHalf P + 1 + 1) := by
        intro j hj; simp only [Finset.mem_Icc, Finset.mem_range] at hj ⊢; omega
      calc _ ≤ ∑ j ∈ Finset.range (2 * majHalf P + 1 + 1),
            (Nat.choose (2 * majHalf P + 1) j : ℝ) * ((majTrialProb P f a) ^ j *
              (1 - majTrialProb P f a) ^ (2 * majHalf P + 1 - j)) :=
            Finset.sum_le_sum_of_subset_of_nonneg hsub fun j _ _ =>
              mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (pow_nonneg hq0' _) (pow_nonneg (by linarith) _))
        _ = (majTrialProb P f a + (1 - majTrialProb P f a)) ^ (2 * majHalf P + 1) := by
            rw [add_pow]; refine Finset.sum_congr rfl fun j _ => by ring
        _ = 1 := by ring
    exact ⟨hnn, hle1⟩
  have hw0_err : |majPoly (majHalf P) (majTrialProb P f a) - blendW0 P s0| ≤
      (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) +
        4 * Real.exp (-P.L ^ 4 / 40000) := by
    have h1 := hmajPoly_lip (majTrialProb P f a) q0 (majTrialProb_bounds P hf a).1
      (majTrialProb_bounds P hf a).2 hq0_bd.1 hq0_bd.2
    have h2 := (blendW0_properties P hL20).2.2.2.2.2 s0 hs0_bd
    have h3 := majB_neg_one_le P
    have htri := abs_sub_le (majPoly (majHalf P) (majTrialProb P f a)) (majPoly (majHalf P) q0) (blendW0 P s0)
    have hB_eq : majB P s0 = majPoly (majHalf P) q0 := rfl
    rw [← hB_eq, abs_sub_comm (majB P s0)] at htri
    have h1' : |majPoly (majHalf P) (majTrialProb P f a) - majB P s0| ≤
        (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) :=
      le_trans h1 (mul_le_mul_of_nonneg_left hq_diff (Nat.cast_nonneg _))
    linarith only [htri, h1', h2, h3]
  exact hw0_err

private lemma signStepKernel_step_res (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L) {m z : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : matOpNorm A ≤ 2 / Real.sqrt (d : ℝ))
    (hH_gn : ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * fineA P * P.L)
    (k : ℕ) :
    let a : GradIn d := (m, A, z)
    let res : GradOut d → EuclideanSpace ℝ (Fin d) := fun y =>
      y.1 - cutoffH1Grad P f m A z - gradBg P • coupledGauss P f a y.2.1 y.2.2
    let resC : GradOut d → EuclideanSpace ℝ (Fin d) := fun y =>
      if ‖res y‖ ≤ 3 * gradBg P then res y else 0
    ∫ τ₂, resC ((signStepKernel P).output (a, k) τ₂)
      ∂canMeasure ((signStepKernel P).toBM (a, k)) f =
    (if scaledP P m A (fineSigma P) z ≤ 8 then
      if decide (majHalf P < k) then
        (P.G)⁻¹ • scaledPGrad P m A (fineSigma P) z +
          (P.G)⁻¹ • (fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
            gradChi P w) • w ∂stdGauss d)
      else (P.G)⁻¹ • cutoffBcGrad P m A z
    else (P.G)⁻¹ • cutoffBcGrad P m A z) - cutoffH1Grad P f m A z := by
  intro a res resC
  set μs := canMeasure ((signStepKernel P).toBM (a, k)) f
  have : IsProbabilityMeasure μs := isProbabilityMeasure_canMeasure _ hf
  have hres_meas : Measurable res :=
    ((measurable_fst.sub_const _).sub ((measurable_coupledGauss_at P hf a).const_smul (gradBg P)))
  have hZk_meas : Measurable (fun τ₂ : Transcript d 1 =>
      coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1 ((signStepKernel P).output (a, k) τ₂).2.2) :=
    meas_comp_eq (measurable_coupledGauss_at P hf a) ((signStepKernel P).measurable_output_at (a, k)) (fun _ => rfl)
  have hZk_law : μs.map (fun τ₂ => coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
      ((signStepKernel P).output (a, k) τ₂).2.2) = stdGauss d := by
    ext s hs; rw [Measure.map_apply hZk_meas hs]
    have hL : (μs ((fun τ₂ => coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
        ((signStepKernel P).output (a, k) τ₂).2.2) ⁻¹' s)).toReal =
        ∫ τ₂, s.indicator (fun _ => (1 : ℝ)) (coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
          ((signStepKernel P).output (a, k) τ₂).2.2) ∂μs := by
      have hi := integral_indicator_const (μ := μs) (1 : ℝ) (hZk_meas hs)
      have heq : ((fun τ₂ => coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
          ((signStepKernel P).output (a, k) τ₂).2.2) ⁻¹' s).indicator (fun _ : Transcript d 1 => (1 : ℝ)) =
          fun τ₂ => s.indicator (fun _ => (1 : ℝ)) (coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
            ((signStepKernel P).output (a, k) τ₂).2.2) := funext fun τ₂ => by
        by_cases h : coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
          ((signStepKernel P).output (a, k) τ₂).2.2 ∈ s <;> simp [Set.indicator, h]
      rw [heq] at hi; simpa [Measure.real] using hi.symm
    have hR : (stdGauss d s).toReal = ∫ x, s.indicator (fun _ => (1 : ℝ)) x ∂stdGauss d := by
      have hi := integral_indicator_const (μ := stdGauss d) (1 : ℝ) hs
      simpa [Measure.real] using hi.symm
    have hind_m : Measurable (s.indicator (fun _ : EuclideanSpace ℝ (Fin d) => (1 : ℝ))) :=
      measurable_const.indicator hs
    have h1 := signStepKernel_step_law P hf hL20 (a := a) hA k hind_m ⟨1, fun x => by
      by_cases h : x ∈ s <;> simp [Set.indicator, h]⟩
    exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp (by rw [hL, h1, hR])
  have hZk_int : Integrable (fun τ₂ => coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
      ((signStepKernel P).output (a, k) τ₂).2.2) μs := by
    have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => w) (stdGauss d) :=
      Integrable.mono' ((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp))
        continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl)
    rw [← hZk_law] at h1
    exact (MeasureTheory.integrable_map_measure h1.aestronglyMeasurable hZk_meas.aemeasurable).mp h1
  have hZk_zero : ∫ τ₂, coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
      ((signStepKernel P).output (a, k) τ₂).2.2 ∂μs = 0 := by
    have hmap := MeasureTheory.integral_map (μ := μs) hZk_meas.aemeasurable
      (by rw [hZk_law]; exact continuous_id.aestronglyMeasurable) (f := fun w : EuclideanSpace ℝ (Fin d) => w)
    rw [hZk_law] at hmap; rw [← hmap]; exact stdGauss_integral_id_eq_zero d
  have hresC_s : ∀ τ₂, resC ((signStepKernel P).output (a, k) τ₂) = res ((signStepKernel P).output (a, k) τ₂) :=
    fun τ₂ => by
      have hle : ‖res ((signStepKernel P).output (a, k) τ₂)‖ ≤ 3 * gradBg P :=
        signStepKernel_step_coup P hf hL20 (a := a) hH_gn hBc_gn hP_gn k τ₂
      dsimp only [resC]; simp only [hle, ↓reduceIte]
  simp_rw [hresC_s]
  have hres_s_int : Integrable (fun τ₂ => res ((signStepKernel P).output (a, k) τ₂)) μs :=
    Integrable.of_bound (meas_comp_eq hres_meas ((signStepKernel P).measurable_output_at (a, k)) (fun _ => rfl)).aestronglyMeasurable
      (3 * gradBg P) (Filter.Eventually.of_forall fun τ₂ => signStepKernel_step_coup P hf hL20 (a := a) hH_gn hBc_gn hP_gn k τ₂)
  have hsm_k : Integrable (fun τ₂ => gradBg P • coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
      ((signStepKernel P).output (a, k) τ₂).2.2) μs := hZk_int.smul (gradBg P)
  have hDz_s_int : Integrable (fun τ₂ => ((signStepKernel P).output (a, k) τ₂).1) μs := by
    have hsp : (fun τ₂ => ((signStepKernel P).output (a, k) τ₂).1) =
        fun τ₂ => res ((signStepKernel P).output (a, k) τ₂) +
          (cutoffH1Grad P f m A z + gradBg P • coupledGauss P f a ((signStepKernel P).output (a, k) τ₂).2.1
            ((signStepKernel P).output (a, k) τ₂).2.2) := funext fun τ₂ => by dsimp [res]; abel
    rw [hsp]; exact hres_s_int.add ((integrable_const _).add hsm_k)
  have heq_sub : ∫ τ₂, res ((signStepKernel P).output (a, k) τ₂) ∂μs =
      (∫ τ₂, ((signStepKernel P).output (a, k) τ₂).1 ∂μs) - cutoffH1Grad P f m A z := by
    have h1 : Integrable (fun τ₂ => ((signStepKernel P).output (a, k) τ₂).1 - cutoffH1Grad P f m A z) μs :=
      hDz_s_int.sub (integrable_const _)
    dsimp only [res]
    rw [integral_sub h1 hsm_k,
      integral_sub hDz_s_int (integrable_const _), integral_const, probReal_univ, one_smul,
      integral_smul, hZk_zero, smul_zero, sub_zero]
  rw [heq_sub, signStepKernel_step_mean P hf hL20 (a := a) hA hBc_gn hP_gn k]

private lemma gradEstKernel_bias_arith (P : StageParams d) (hL_ge : 500000 ≤ P.L)
    (hkill : P.L ^ 10 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-(1 / 8 : ℝ) * P.L ^ 2) ≤ (10 ^ 12 : ℝ)⁻¹)
    {qM w0 : ℝ}
    (hw0_err : |qM - w0| ≤ (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) +
      4 * Real.exp (-P.L ^ 4 / 40000)) :
    |qM - w0| * (32 * fineA P * P.L / P.G) +
      (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) ≤ Real.exp (-P.L ^ 2 / 32) := by
  have hL2 : 2 ≤ P.L := by linarith
  have hG0 := P.hG0; have hG1 := P.hG1; have hA0 := fineA_pos P; have hL0 := P.L_pos
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have ha_le : fineA P ≤ 1000 * (d : ℝ) := by
    unfold fineA StageParams.R StageParams.κ
    have h1 : Real.sqrt (d : ℝ) ≤ (d : ℝ) := by
      rw [Real.sqrt_le_left (Nat.cast_nonneg d)]; nlinarith
    have h2 : (d : ℝ) ^ ((1 / 6 : ℝ)) ≤ Real.sqrt (d : ℝ) := by
      rw [Real.sqrt_eq_rpow]
      exact Real.rpow_le_rpow_of_exponent_le hd1 (by norm_num)
    have h3 : Real.sqrt (d : ℝ) * (d : ℝ) ^ ((1 / 6 : ℝ)) ≤ (d : ℝ) := by
      calc Real.sqrt (d : ℝ) * (d : ℝ) ^ ((1 / 6 : ℝ)) ≤ Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) :=
            mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)
        _ = (d : ℝ) := Real.mul_self_sqrt (Nat.cast_nonneg d)
    nlinarith
  have hexp_split : Real.exp (-P.L ^ 2 / 4) = Real.exp (-(1 / 8 : ℝ) * P.L ^ 2) * Real.exp (-P.L ^ 2 / 8) := by
    rw [← Real.exp_add]; congr 1; ring
  have hexp_32 : Real.exp (-P.L ^ 2 / 8) ≤ Real.exp (-P.L ^ 2 / 32) :=
    Real.exp_le_exp.mpr (by nlinarith [sq_nonneg P.L])
  have hexp_4 : Real.exp (-P.L ^ 4 / 40000) ≤ Real.exp (-P.L ^ 2 / 4) := by
    refine Real.exp_le_exp.mpr ?_
    have hL2_ge : (100000 : ℝ) ≤ P.L ^ 2 := by
      have : (500000 : ℝ) ^ 2 ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2; linarith
    nlinarith [sq_nonneg P.L]
  have hδ_inv : 800 / radDelta P.G = 8 * 10 ^ 7 / P.G := by unfold radDelta; field_simp [hG0.ne']; ring
  have hM0_div' : (majM0 P : ℝ) / (2 * majScale P) ≤ P.L ^ 6 := by
    have h1 := majM0_le_two_pow P
    have hM2 : (200 : ℝ) ≤ 2 * majScale P := by unfold majScale; linarith
    calc (majM0 P : ℝ) / (2 * majScale P) ≤ (4 * P.L ^ 6) / 200 :=
          div_le_div₀ (by positivity) h1 (by norm_num) hM2
      _ ≤ P.L ^ 6 := by linarith [pow_pos P.L_pos 6]
  have hqw_simple : |qM - w0| ≤ (10 ^ 8 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) := by
    have hA' : (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) ≤
        (8 * 10 ^ 7 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) := by
      rw [show (majM0 P : ℝ) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) / (2 * majScale P)) =
        ((majM0 P : ℝ) / (2 * majScale P)) * ((800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4)) by ring, hδ_inv]
      calc ((majM0 P : ℝ) / (2 * majScale P)) * ((8 * 10 ^ 7 / P.G) * Real.exp (-P.L ^ 2 / 4))
          ≤ P.L ^ 6 * ((8 * 10 ^ 7 / P.G) * Real.exp (-P.L ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_right hM0_div' (by positivity)
        _ = (8 * 10 ^ 7 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) := by ring
    have hB' : 4 * Real.exp (-P.L ^ 4 / 40000) ≤ (2 * 10 ^ 7 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) := by
      have h4 : (4 : ℝ) ≤ 2 * 10 ^ 7 * P.L ^ 6 / P.G := by
        rw [le_div_iff₀ hG0]
        have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
        nlinarith [hG1]
      exact mul_le_mul h4 hexp_4 (Real.exp_pos _).le (by positivity)
    linarith only [hw0_err, hA', hB',
      show (8 * 10 ^ 7 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) +
        (2 * 10 ^ 7 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) =
        (10 ^ 8 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4) by ring]
  have hcomb : |qM - w0| * (32 * fineA P * P.L / P.G) +
      (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) ≤
      10 ^ 12 * (P.L ^ 10 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-(1 / 8 : ℝ) * P.L ^ 2)) *
        Real.exp (-P.L ^ 2 / 32) := by
    have hdG_ge1 : (1 : ℝ) ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith [hd1, hG1]
    have hdG2_le : ((d : ℝ) / P.G) ^ 2 ≤ ((d : ℝ) / P.G) ^ 4 := pow_le_pow_right₀ hdG_ge1 (by omega)
    have hL_abs : (32 * 10 ^ 11 + 8 * 10 ^ 10 : ℝ) * P.L ^ 7 ≤ 10 ^ 12 * P.L ^ 10 := by
      have hL3 : (4 : ℝ) ≤ P.L ^ 3 := by
        have : (2 : ℝ) ^ 3 ≤ P.L ^ 3 := pow_le_pow_left₀ (by norm_num) hL2 3; linarith
      calc (32 * 10 ^ 11 + 8 * 10 ^ 10 : ℝ) * P.L ^ 7 ≤ (4 * 10 ^ 12) * P.L ^ 7 :=
            mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
        _ = 10 ^ 12 * (4 * P.L ^ 7) := by ring
        _ ≤ 10 ^ 12 * (P.L ^ 3 * P.L ^ 7) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hL3 (by positivity)) (by positivity)
        _ = 10 ^ 12 * P.L ^ 10 := by ring
    have h1_term7 : |qM - w0| * (32 * fineA P * P.L / P.G) ≤
        (32 * 10 ^ 11) * P.L ^ 7 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4) := by
      have ha_d : 32 * fineA P * P.L / P.G ≤ 32000 * P.L * ((d : ℝ) / P.G) := by
        rw [show 32 * fineA P * P.L / P.G = 32 * P.L * (fineA P / P.G) by ring]
        have : fineA P / P.G ≤ 1000 * ((d : ℝ) / P.G) := by
          rw [show 1000 * ((d : ℝ) / P.G) = (1000 * (d : ℝ)) / P.G by ring]
          exact div_le_div_of_nonneg_right ha_le hG0.le
        nlinarith [P.L_pos]
      calc |qM - w0| * (32 * fineA P * P.L / P.G)
          ≤ ((10 ^ 8 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4)) * (32000 * P.L * ((d : ℝ) / P.G)) :=
            mul_le_mul hqw_simple ha_d (by positivity) (by positivity)
        _ ≤ (32 * 10 ^ 11) * P.L ^ 7 * (((d : ℝ) / P.G) ^ 2) * Real.exp (-P.L ^ 2 / 4) := by
            have hGinv : 1 / P.G ≤ (d : ℝ) / P.G := div_le_div_of_nonneg_right hd1 hG0.le
            have heq : ((10 ^ 8 * P.L ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 4)) * (32000 * P.L * ((d : ℝ) / P.G)) =
                (32 * 10 ^ 11) * P.L ^ 7 * ((1 / P.G) * ((d : ℝ) / P.G)) * Real.exp (-P.L ^ 2 / 4) := by ring
            rw [heq]
            refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ (by positivity)) (Real.exp_pos _).le
            calc (1 / P.G) * ((d : ℝ) / P.G) ≤ ((d : ℝ) / P.G) * ((d : ℝ) / P.G) :=
                  mul_le_mul_of_nonneg_right hGinv (by positivity)
              _ = ((d : ℝ) / P.G) ^ 2 := (sq _).symm
        _ ≤ (32 * 10 ^ 11) * P.L ^ 7 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hdG2_le (by positivity)) (Real.exp_pos _).le
    have h2_term7 : (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) ≤
        (8 * 10 ^ 10) * P.L ^ 7 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4) := by
      rw [hδ_inv]
      have h1 : (fineA P / P.G) * (8 * 10 ^ 7 / P.G) ≤ 8 * 10 ^ 10 * ((d : ℝ) / P.G) ^ 2 := by
        have hA1 : fineA P / P.G ≤ 1000 * ((d : ℝ) / P.G) := by
          rw [show 1000 * ((d : ℝ) / P.G) = (1000 * (d : ℝ)) / P.G by ring]
          exact div_le_div_of_nonneg_right ha_le hG0.le
        have hGinv : 1 / P.G ≤ (d : ℝ) / P.G := div_le_div_of_nonneg_right hd1 hG0.le
        calc (fineA P / P.G) * (8 * 10 ^ 7 / P.G)
            = 8 * 10 ^ 7 * ((fineA P / P.G) * (1 / P.G)) := by ring
          _ ≤ 8 * 10 ^ 7 * ((1000 * ((d : ℝ) / P.G)) * ((d : ℝ) / P.G)) :=
              mul_le_mul_of_nonneg_left (mul_le_mul hA1 hGinv (by positivity) (by positivity)) (by norm_num)
          _ = 8 * 10 ^ 10 * ((d : ℝ) / P.G) ^ 2 := by ring
      have h1_L7 : (1 : ℝ) ≤ P.L ^ 7 := one_le_pow₀ P.L_ge_one
      calc (fineA P / P.G) * (8 * 10 ^ 7 / P.G) * Real.exp (-P.L ^ 2 / 4)
          ≤ (8 * 10 ^ 10 * ((d : ℝ) / P.G) ^ 2) * Real.exp (-P.L ^ 2 / 4) :=
            mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
        _ ≤ ((8 * 10 ^ 10) * P.L ^ 7 * ((d : ℝ) / P.G) ^ 4) * Real.exp (-P.L ^ 2 / 4) := by
            refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
            have : (8 * 10 ^ 10 : ℝ) * ((d : ℝ) / P.G) ^ 2 = (8 * 10 ^ 10) * 1 * ((d : ℝ) / P.G) ^ 2 := by ring
            rw [this]
            exact mul_le_mul (mul_le_mul_of_nonneg_left h1_L7 (by norm_num)) hdG2_le (by positivity) (by positivity)
    calc |qM - w0| * (32 * fineA P * P.L / P.G) +
          (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4)
        ≤ ((32 * 10 ^ 11 + 8 * 10 ^ 10 : ℝ) * P.L ^ 7) * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4) := by
          linarith only [h1_term7, h2_term7]
      _ ≤ (10 ^ 12 * P.L ^ 10) * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hL_abs (by positivity)) (Real.exp_pos _).le
      _ = 10 ^ 12 * (P.L ^ 10 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-(1 / 8 : ℝ) * P.L ^ 2)) *
            Real.exp (-P.L ^ 2 / 8) := by rw [hexp_split]; ring
      _ ≤ 10 ^ 12 * (P.L ^ 10 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-(1 / 8 : ℝ) * P.L ^ 2)) *
            Real.exp (-P.L ^ 2 / 32) :=
          mul_le_mul_of_nonneg_left hexp_32 (by positivity)
  calc _ ≤ 10 ^ 12 * (10 ^ 12 : ℝ)⁻¹ * Real.exp (-P.L ^ 2 / 32) :=
        le_trans hcomb (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hkill (by norm_num)) (Real.exp_pos _).le)
    _ = Real.exp (-P.L ^ 2 / 32) := by norm_num

private lemma gradEstKernel_bias (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL_ge : 500000 ≤ P.L)
    (hkill : P.L ^ 10 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-(1 / 8 : ℝ) * P.L ^ 2) ≤ (10 ^ 12 : ℝ)⁻¹)
    {m z : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : matOpNorm A ≤ 2 / Real.sqrt (d : ℝ))
    (hH_gn : ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * fineA P * P.L)
    (hF_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledFGrad P f m A (fineSigma P) z‖ ≤ 12 * fineA P * P.L) :
    let a : GradIn d := (m, A, z)
    ‖(∫ τ, ((gradEstKernel P).output a τ).1 ∂canMeasure ((gradEstKernel P).toBM a) f) -
      cutoffH1Grad P f m A z‖ ≤ Real.exp (-P.L ^ 2 / 32) := by
  intro a
  set μ := canMeasure ((gradEstKernel P).toBM a) f
  set out := (gradEstKernel P).output a
  let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
  have hL20 : 20 ≤ P.L := by linarith
  have hL2 : 2 ≤ P.L := by linarith
  have hG0 := P.hG0; have hG1 := P.hG1; have hA0 := fineA_pos P; have hL0 := P.L_pos; have hδ0 := radDelta_pos hG0; have hσ0 := fineSigma_pos P
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  have hZ₀_meas : Measurable Z₀ :=
    meas_comp_eq (measurable_coupledGauss_at P hf a) ((gradEstKernel P).measurable_output_at a) (fun _ => rfl)
  have h1_law : μ.map Z₀ = stdGauss d := gradEstKernel_law P hf hL20 (a := a) hA
  have h2_coup : ∀ τ, ‖(out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P :=
    fun τ => gradEstKernel_coup P hf hL20 hH_gn hBc_gn hP_gn τ
  have hpres_maj := majKernel_preserves_a P a
  have hZ₀_norm1 : Integrable (fun τ => ‖Z₀ τ‖) μ := by
    have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    rw [← h1_law] at h1
    exact (MeasureTheory.integrable_map_measure h1.aestronglyMeasurable hZ₀_meas.aemeasurable).mp h1
  have hZ₀_int : Integrable Z₀ μ :=
    Integrable.mono' hZ₀_norm1 hZ₀_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl)
  have hZ₀_zero : ∫ τ, Z₀ τ ∂μ = 0 := by
    have hmap := MeasureTheory.integral_map (μ := μ) hZ₀_meas.aemeasurable
      (by rw [h1_law]; exact continuous_id.aestronglyMeasurable) (f := fun w : EuclideanSpace ℝ (Fin d) => w)
    rw [h1_law] at hmap; rw [← hmap]; exact stdGauss_integral_id_eq_zero d
  let res : GradOut d → EuclideanSpace ℝ (Fin d) := fun y =>
    y.1 - cutoffH1Grad P f m A z - gradBg P • coupledGauss P f a y.2.1 y.2.2
  have hres_meas : Measurable res :=
    ((measurable_fst.sub_const _).sub ((measurable_coupledGauss_at P hf a).const_smul (gradBg P)))
  have hres_int : Integrable (fun τ => res (out τ)) μ :=
    Integrable.of_bound (meas_comp_eq hres_meas ((gradEstKernel P).measurable_output_at a) (fun _ => rfl)).aestronglyMeasurable
      (3 * gradBg P) (Filter.Eventually.of_forall fun τ => h2_coup τ)
  have hD_eq_res : ∫ τ, (out τ).1 ∂μ - cutoffH1Grad P f m A z = ∫ τ, res (out τ) ∂μ := by
    have hsplit : (fun τ => (out τ).1) = fun τ => res (out τ) + (cutoffH1Grad P f m A z + gradBg P • Z₀ τ) :=
      funext fun τ => by dsimp [res, Z₀]; abel
    have hsm : Integrable (fun τ => gradBg P • Z₀ τ) μ := hZ₀_int.smul (gradBg P)
    have hadd : Integrable (fun τ => cutoffH1Grad P f m A z + gradBg P • Z₀ τ) μ :=
      (integrable_const _).add hsm
    rw [hsplit, integral_add hres_int hadd,
      integral_add (integrable_const _) hsm, integral_const, probReal_univ, one_smul,
      integral_smul, hZ₀_zero, smul_zero, add_zero]
    abel
  rw [hD_eq_res]
  let resC : GradOut d → EuclideanSpace ℝ (Fin d) := fun y =>
    if ‖res y‖ ≤ 3 * gradBg P then res y else 0
  have hresC_meas : Measurable resC :=
    meas_ite (hres_meas.norm measurableSet_Iic) hres_meas measurable_const
  have hresC_bd : ∀ y, ‖resC y‖ ≤ 3 * gradBg P := fun y => by
    dsimp [resC]; split_ifs with h
    · exact h
    · rw [norm_zero]; exact mul_nonneg (by norm_num) (gradBg_pos P).le
  have hresC_eq : ∀ τ, res (out τ) = resC (out τ) := fun τ => by
    have hle : ‖res (out τ)‖ ≤ 3 * gradBg P := h2_coup τ
    dsimp only [resC]; simp only [hle, ↓reduceIte]
  have hstep_res := signStepKernel_step_res P hf hL20 hA hH_gn hBc_gn hP_gn
  -- Now split `scaledP ≤ 8` vs `8 < scaledP`!
  by_cases hp8 : scaledP P m A (fineSigma P) z ≤ 8
  · -- Evaluate `∫ τ, res (out τ) ∂μ` coordinate-wise against every unit `u`:
    have hres_eq_val : ∫ τ, res (out τ) ∂μ =
        let qM := majPoly (majHalf P) (majTrialProb P f a)
        let gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
          gradChi P w) • w ∂stdGauss d
        qM • ((P.G)⁻¹ • (scaledPGrad P m A (fineSigma P) z + gU_trunc)) +
          (1 - qM) • ((P.G)⁻¹ • cutoffBcGrad P m A z) - cutoffH1Grad P f m A z := by
      ext i
      let ei := EuclideanSpace.single i (1 : ℝ)
      have hcomm := (((innerSL ℝ).flip ei).integral_comp_comm hres_int).symm
      change inner ℝ (∫ τ, res (out τ) ∂μ) ei = ∫ τ, inner ℝ (res (out τ)) ei ∂μ at hcomm
      have hei_norm : ‖ei‖ = 1 := by
        have hsq : ‖ei‖ ^ 2 = 1 := by
          rw [EuclideanSpace.norm_sq_eq]
          have h1 : ∀ j : Fin d, ‖ei j‖ ^ 2 = if j = i then 1 else 0 := fun j => by
            simp [ei, EuclideanSpace.single]
          simp only [h1, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        have h := congrArg Real.sqrt hsq
        rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] at h; exact h
      have hi_eq : inner ℝ (∫ τ, res (out τ) ∂μ) ei =
          inner ℝ (let qM := majPoly (majHalf P) (majTrialProb P f a)
            let gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
              gradChi P w) • w ∂stdGauss d
            qM • ((P.G)⁻¹ • (scaledPGrad P m A (fineSigma P) z + gU_trunc)) +
              (1 - qM) • ((P.G)⁻¹ • cutoffBcGrad P m A z) - cutoffH1Grad P f m A z) ei := by
        rw [hcomm]
        simp_rw [hresC_eq]
        let Φi : GradOut d → ℝ := fun y => inner ℝ (resC y) ei
        have hΦi_meas : Measurable Φi := ((innerSL ℝ).flip ei).continuous.measurable.comp hresC_meas
        have hΦi_bd : ∀ y, |Φi y| ≤ 3 * gradBg P := fun y => by
          dsimp [Φi]
          calc |inner ℝ (resC y) ei| ≤ ‖resC y‖ * ‖ei‖ := abs_real_inner_le_norm _ _
            _ = ‖resC y‖ := by rw [hei_norm, mul_one]
            _ ≤ 3 * gradBg P := hresC_bd y
        change ∫ τ, Φi (out τ) ∂μ = _
        rw [gradEstKernel_pure_out P hf a hΦi_meas ⟨3 * gradBg P, hΦi_bd⟩,
          HaltingKernel.integral_comp_out (majKernel P) (signStepKernel P) (a, 0) hf hΦi_meas (C := 3 * gradBg P) hΦi_bd]
        set gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
          gradChi P w) • w ∂stdGauss d
        set vT := (P.G)⁻¹ • (scaledPGrad P m A (fineSigma P) z + gU_trunc) - cutoffH1Grad P f m A z
        set vF := (P.G)⁻¹ • cutoffBcGrad P m A z - cutoffH1Grad P f m A z
        have hcongr : ∀ τ₁, (∫ τ₂, Φi ((signStepKernel P).output ((majKernel P).output (a, 0) τ₁) τ₂)
            ∂canMeasure ((signStepKernel P).toBM ((majKernel P).output (a, 0) τ₁)) f) =
            (if majHalf P < ((majKernel P).output (a, 0) τ₁).2 then (1 : ℝ) else 0) *
              (inner ℝ vT ei - inner ℝ vF ei) + inner ℝ vF ei := fun τ₁ => by
          set o1 := (majKernel P).output (a, 0) τ₁
          have ho1 : o1 = (a, o1.2) := Prod.ext (hpres_maj τ₁) rfl
          rw [ho1]
          set μs := canMeasure ((signStepKernel P).toBM (a, o1.2)) f
          have : IsProbabilityMeasure μs := isProbabilityMeasure_canMeasure _ hf
          have hrc_int : Integrable (fun τ₂ => resC ((signStepKernel P).output (a, o1.2) τ₂)) μs :=
            Integrable.of_bound (meas_comp_eq hresC_meas ((signStepKernel P).measurable_output_at (a, o1.2)) (fun _ => rfl)).aestronglyMeasurable
              (3 * gradBg P) (Filter.Eventually.of_forall fun τ₂ => hresC_bd _)
          have hcm := ((innerSL ℝ).flip ei).integral_comp_comm hrc_int
          change ∫ τ₂, Φi ((signStepKernel P).output (a, o1.2) τ₂) ∂μs =
            inner ℝ (∫ τ₂, resC ((signStepKernel P).output (a, o1.2) τ₂) ∂μs) ei at hcm
          rw [hcm, hstep_res o1.2]
          simp only [hp8, ↓reduceIte]
          by_cases hk : majHalf P < o1.2
          · simp only [hk, decide_true, ↓reduceIte, one_mul, sub_add_cancel, vT, gU_trunc, smul_add, a]
          · simp only [hk, decide_false, Bool.false_eq_true, ↓reduceIte, zero_mul, zero_add, vF]
        simp_rw [hcongr]
        have : IsProbabilityMeasure (canMeasure ((majKernel P).toBM (a, 0)) f) := isProbabilityMeasure_canMeasure _ hf
        have hind_int : Integrable (fun τ₁ => if majHalf P < ((majKernel P).output (a, 0) τ₁).2 then (1 : ℝ) else 0)
            (canMeasure ((majKernel P).toBM (a, 0)) f) :=
          Integrable.of_bound (meas_comp_eq (Measurable.of_discrete (f := fun k : ℕ => if majHalf P < k then (1 : ℝ) else 0))
            (meas_comp_eq measurable_snd ((majKernel P).measurable_output_at (a, 0)) (fun _ => rfl)) (fun _ => rfl)).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun _ => by split_ifs <;> simp)
        rw [integral_add (hind_int.mul_const _) (integrable_const _), integral_mul_const,
          majKernel_prob_true P hf (a := a) hp8, integral_const, probReal_univ, one_smul]
        dsimp only [vT, vF]
        simp only [inner_sub_left, inner_add_left, real_inner_smul_left]
        ring
      simpa only [ei, EuclideanSpace.inner_single_right, conj_trivial, one_mul] using hi_eq
    rw [hres_eq_val]
    set gU_trunc := fineA P • ∫ w, ((radExt f P.G (gradX P a w) - radPenalty P.G (gradX P a w)) *
      gradChi P w) • w ∂stdGauss d
    have hU_grad_err := gradEstKernel_bias_le8_trunc P hf hL2 hA hp8
    set s0 := scaledF P f m A (fineSigma P) z - cutoffBc P m A z
    have hw0_err := gradEstKernel_bias_le8_maj P hf hL20 hA hp8
    have hqM_bd : 0 ≤ majPoly (majHalf P) (majTrialProb P f a) ∧ majPoly (majHalf P) (majTrialProb P f a) ≤ 1 := by
      have ⟨hq0', hq1'⟩ := majTrialProb_bounds P hf a
      have hnn : 0 ≤ majPoly (majHalf P) (majTrialProb P f a) := by
        unfold majPoly
        exact Finset.sum_nonneg fun j _ => mul_nonneg (Nat.cast_nonneg _)
          (mul_nonneg (pow_nonneg hq0' _) (pow_nonneg (by linarith) _))
      have hle1 : majPoly (majHalf P) (majTrialProb P f a) ≤ 1 := by
        unfold majPoly
        have hsub : Finset.Icc (majHalf P + 1) (2 * majHalf P + 1) ⊆ Finset.range (2 * majHalf P + 1 + 1) := by
          intro j hj; simp only [Finset.mem_Icc, Finset.mem_range] at hj ⊢; omega
        calc _ ≤ ∑ j ∈ Finset.range (2 * majHalf P + 1 + 1),
              (Nat.choose (2 * majHalf P + 1) j : ℝ) * ((majTrialProb P f a) ^ j *
                (1 - majTrialProb P f a) ^ (2 * majHalf P + 1 - j)) :=
              Finset.sum_le_sum_of_subset_of_nonneg hsub fun j _ _ =>
                mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (pow_nonneg hq0' _) (pow_nonneg (by linarith) _))
          _ = (majTrialProb P f a + (1 - majTrialProb P f a)) ^ (2 * majHalf P + 1) := by
              rw [add_pow]; refine Finset.sum_congr rfl fun j _ => by ring
          _ = 1 := by ring
      exact ⟨hnn, hle1⟩
    -- Combine (A) and (B) into the final norm bound `≤ exp(-L^2 / 32)`!
    set qM := majPoly (majHalf P) (majTrialProb P f a)
    set w0 := blendW0 P s0
    have hH1_def : cutoffH1Grad P f m A z =
        w0 • ((P.G)⁻¹ • scaledFGrad P f m A (fineSigma P) z) +
        (1 - w0) • ((P.G)⁻¹ • cutoffBcGrad P m A z) := by
      unfold cutoffH1Grad cutoffHGrad; simp only [hp8, ↓reduceIte]; dsimp [w0, s0]
      rw [smul_add, smul_comm P.G⁻¹ (1 - blendW0 P _), smul_comm P.G⁻¹ (blendW0 P _), add_comm]
    have hF_split : scaledPGrad P m A (fineSigma P) z + gU_trunc =
        scaledFGrad P f m A (fineSigma P) z - (scaledUGrad P f m A (fineSigma P) z - gU_trunc) := by
      unfold scaledUGrad; abel
    have hrew_diff : qM • ((P.G)⁻¹ • (scaledPGrad P m A (fineSigma P) z + gU_trunc)) +
        (1 - qM) • ((P.G)⁻¹ • cutoffBcGrad P m A z) - cutoffH1Grad P f m A z =
        (qM - w0) • ((P.G)⁻¹ • (scaledFGrad P f m A (fineSigma P) z - cutoffBcGrad P m A z)) -
        (qM * (P.G)⁻¹) • (scaledUGrad P f m A (fineSigma P) z - gU_trunc) := by
      rw [hH1_def, hF_split]; module
    rw [hrew_diff]
    have hpart1 : ‖(qM - w0) • ((P.G)⁻¹ • (scaledFGrad P f m A (fineSigma P) z - cutoffBcGrad P m A z))‖ ≤
        |qM - w0| * (32 * fineA P * P.L / P.G) := by
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0)]
      have hg : ‖scaledFGrad P f m A (fineSigma P) z - cutoffBcGrad P m A z‖ ≤ 32 * fineA P * P.L :=
        le_trans (norm_sub_le _ _) (by linarith [hF_gn hp8, hBc_gn])
      calc |qM - w0| * (P.G⁻¹ * ‖scaledFGrad P f m A (fineSigma P) z - cutoffBcGrad P m A z‖)
          ≤ |qM - w0| * (P.G⁻¹ * (32 * fineA P * P.L)) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hg (inv_pos.mpr hG0).le) (abs_nonneg _)
        _ = |qM - w0| * (32 * fineA P * P.L / P.G) := by ring
    have hpart2 : ‖(qM * (P.G)⁻¹) • (scaledUGrad P f m A (fineSigma P) z - gU_trunc)‖ ≤
        (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg hqM_bd.1 (inv_pos.mpr hG0).le)]
      calc qM * P.G⁻¹ * ‖scaledUGrad P f m A (fineSigma P) z - gU_trunc‖
          ≤ 1 * P.G⁻¹ * (fineA P * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4)) :=
            mul_le_mul (mul_le_mul_of_nonneg_right hqM_bd.2 (inv_pos.mpr hG0).le) hU_grad_err (norm_nonneg _) (by positivity)
        _ = (fineA P / P.G) * (800 / radDelta P.G) * Real.exp (-P.L ^ 2 / 4) := by ring
    have htot_le := gradEstKernel_bias_arith P hL_ge hkill hw0_err
    exact le_trans (norm_sub_le _ _) (le_trans (add_le_add hpart1 hpart2) htot_le)
  · -- Case `8 < scaledP`: bias is EXACTLY `0`!
    have hres_zero : ∫ τ, res (out τ) ∂μ = 0 := by
      ext i
      let ei := EuclideanSpace.single i (1 : ℝ)
      have hcomm := (((innerSL ℝ).flip ei).integral_comp_comm hres_int).symm
      change inner ℝ (∫ τ, res (out τ) ∂μ) ei = ∫ τ, inner ℝ (res (out τ)) ei ∂μ at hcomm
      have hei_norm : ‖ei‖ = 1 := by
        have hsq : ‖ei‖ ^ 2 = 1 := by
          rw [EuclideanSpace.norm_sq_eq]
          have h1 : ∀ j : Fin d, ‖ei j‖ ^ 2 = if j = i then 1 else 0 := fun j => by
            simp [ei, EuclideanSpace.single]
          simp only [h1, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        have h := congrArg Real.sqrt hsq
        rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] at h; exact h
      have hi0 : inner ℝ (∫ τ, res (out τ) ∂μ) ei = 0 := by
        rw [hcomm]; simp_rw [hresC_eq]
        let Φi : GradOut d → ℝ := fun y => inner ℝ (resC y) ei
        have hΦi_meas : Measurable Φi := ((innerSL ℝ).flip ei).continuous.measurable.comp hresC_meas
        have hΦi_bd : ∀ y, |Φi y| ≤ 3 * gradBg P := fun y => by
          dsimp [Φi]; calc |inner ℝ (resC y) ei| ≤ ‖resC y‖ * ‖ei‖ := abs_real_inner_le_norm _ _
            _ = ‖resC y‖ := by rw [hei_norm, mul_one]
            _ ≤ 3 * gradBg P := hresC_bd y
        change ∫ τ, Φi (out τ) ∂μ = 0
        rw [gradEstKernel_pure_out P hf a hΦi_meas ⟨3 * gradBg P, hΦi_bd⟩,
          HaltingKernel.integral_comp_out (majKernel P) (signStepKernel P) (a, 0) hf hΦi_meas (C := 3 * gradBg P) hΦi_bd]
        have hcongr : ∀ τ₁, (∫ τ₂, Φi ((signStepKernel P).output ((majKernel P).output (a, 0) τ₁) τ₂)
            ∂canMeasure ((signStepKernel P).toBM ((majKernel P).output (a, 0) τ₁)) f) = 0 := fun τ₁ => by
          set o1 := (majKernel P).output (a, 0) τ₁
          have ho1 : o1 = (a, o1.2) := Prod.ext (hpres_maj τ₁) rfl
          rw [ho1]
          set μs := canMeasure ((signStepKernel P).toBM (a, o1.2)) f
          have : IsProbabilityMeasure μs := isProbabilityMeasure_canMeasure _ hf
          have hrc_int : Integrable (fun τ₂ => resC ((signStepKernel P).output (a, o1.2) τ₂)) μs :=
            Integrable.of_bound (meas_comp_eq hresC_meas ((signStepKernel P).measurable_output_at (a, o1.2)) (fun _ => rfl)).aestronglyMeasurable
              (3 * gradBg P) (Filter.Eventually.of_forall fun τ₂ => hresC_bd _)
          have hcm := ((innerSL ℝ).flip ei).integral_comp_comm hrc_int
          change ∫ τ₂, Φi ((signStepKernel P).output (a, o1.2) τ₂) ∂μs =
            inner ℝ (∫ τ₂, resC ((signStepKernel P).output (a, o1.2) τ₂) ∂μs) ei at hcm
          rw [hcm, hstep_res o1.2]
          have hH_eq : cutoffH1Grad P f m A z = (P.G)⁻¹ • cutoffBcGrad P m A z := by
            unfold cutoffH1Grad cutoffHGrad; simp [hp8]
          simp [hp8, hH_eq]
        simp_rw [hcongr]; simp
      simpa only [ei, EuclideanSpace.inner_single_right, conj_trivial, one_mul, PiLp.zero_apply] using hi0
    rw [hres_zero, norm_zero]; exact (Real.exp_pos _).le

private lemma gradEstKernel_sec (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL20 : 20 ≤ P.L)
    {m z : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : matOpNorm A ≤ 2 / Real.sqrt (d : ℝ))
    (hH_gn : ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L)
    (hBc_gn : ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L)
    (hP_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * fineA P * P.L) :
    let a : GradIn d := (m, A, z)
    ∫ τ, ‖((gradEstKernel P).output a τ).1‖ ^ 2 ∂canMeasure ((gradEstKernel P).toBM a) f ≤
      40 * (d : ℝ) * gradBg P ^ 2 := by
  intro a
  set μ := canMeasure ((gradEstKernel P).toBM a) f
  set out := (gradEstKernel P).output a
  let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
  have hG0 := P.hG0
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  have hZ₀_meas : Measurable Z₀ :=
    (measurable_coupledGauss_at P hf a).comp ((gradEstKernel P).measurable_output_at a)
  have h1_law : μ.map Z₀ = stdGauss d := gradEstKernel_law P hf hL20 (a := a) hA
  have h2_coup : ∀ τ, ‖(out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P :=
    fun τ => gradEstKernel_coup P hf hL20 hH_gn hBc_gn hP_gn τ
  have hZ₀_norm2 : Integrable (fun τ => ‖Z₀ τ‖ ^ 2) μ := by
    have h1 := stdGauss_integrable_norm_pow d 2
    rw [← h1_law] at h1
    exact (MeasureTheory.integrable_map_measure h1.aestronglyMeasurable hZ₀_meas.aemeasurable).mp h1
  have hBg := gradBg_pos P
  have hH1_gn : ‖cutoffH1Grad P f m A z‖ ≤ gradBg P := by
    unfold cutoffH1Grad gradBg
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    refine div_le_div_of_nonneg_right ?_ hG0.le
    have hL49 : (20 : ℝ) ≤ P.L ^ 49 := le_trans (by simpa [pow_one] using hL20) (pow_le_pow_right₀ P.L_ge_one (by omega : 1 ≤ 49))
    calc ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L := hH_gn
      _ ≤ P.L ^ 49 * fineA P * P.L := by
          have := mul_le_mul_of_nonneg_right hL49 (mul_pos (fineA_pos P) P.L_pos).le
          linarith only [this, show 20 * fineA P * P.L = 20 * (fineA P * P.L) by ring,
            show P.L ^ 49 * fineA P * P.L = P.L ^ 49 * (fineA P * P.L) by ring]
      _ = fineA P * P.L ^ 50 := by ring
  have hpt : ∀ τ, ‖(out τ).1‖ ^ 2 ≤ 32 * gradBg P ^ 2 + 2 * gradBg P ^ 2 * ‖Z₀ τ‖ ^ 2 := fun τ => by
    have hsp : (out τ).1 = ((out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ) +
        cutoffH1Grad P f m A z + gradBg P • Z₀ τ := by abel
    have hn : ‖(out τ).1‖ ≤ 4 * gradBg P + gradBg P * ‖Z₀ τ‖ := by
      rw [hsp]
      have htri := le_trans
        (norm_add_le (((out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ) + cutoffH1Grad P f m A z) (gradBg P • Z₀ τ))
        (add_le_add (norm_add_le ((out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ) (cutoffH1Grad P f m A z)) le_rfl)
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hBg] at htri
      linarith only [htri, h2_coup τ, hH1_gn]
    have hnn_r : 0 ≤ 4 * gradBg P + gradBg P * ‖Z₀ τ‖ := by positivity
    have hsq := sq_le_sq' (by linarith [norm_nonneg (out τ).1, hnn_r]) hn
    have h2 : (4 * gradBg P + gradBg P * ‖Z₀ τ‖) ^ 2 ≤ 2 * (4 * gradBg P) ^ 2 + 2 * (gradBg P * ‖Z₀ τ‖) ^ 2 := by
      nlinarith [sq_nonneg (4 * gradBg P - gradBg P * ‖Z₀ τ‖)]
    nlinarith only [hsq, h2]
  have hint_r : Integrable (fun τ => 32 * gradBg P ^ 2 + 2 * gradBg P ^ 2 * ‖Z₀ τ‖ ^ 2) μ :=
    (integrable_const _).add (hZ₀_norm2.const_mul _)
  have hint_l : Integrable (fun τ => ‖(out τ).1‖ ^ 2) μ :=
    Integrable.mono' hint_r
      (((measurable_fst.comp ((gradEstKernel P).measurable_output_at a)).norm.pow_const 2).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun τ => by rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hpt τ)
  have hZ_sq : ∫ τ, ‖Z₀ τ‖ ^ 2 ∂μ = (d : ℝ) := by
    have hmap := MeasureTheory.integral_map (μ := μ) hZ₀_meas.aemeasurable
      (by rw [h1_law]; exact (continuous_norm.pow 2).aestronglyMeasurable) (f := fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ 2)
    rw [h1_law] at hmap; rw [← hmap, stdGauss_integral_norm_sq d]
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  calc ∫ τ, ‖(out τ).1‖ ^ 2 ∂μ
      ≤ ∫ τ, (32 * gradBg P ^ 2 + 2 * gradBg P ^ 2 * ‖Z₀ τ‖ ^ 2) ∂μ := integral_mono hint_l hint_r hpt
    _ = 32 * gradBg P ^ 2 + 2 * gradBg P ^ 2 * (d : ℝ) := by
        rw [integral_add (integrable_const _) (hZ₀_norm2.const_mul _), integral_const, probReal_univ, one_smul,
          integral_const_mul, hZ_sq]
    _ ≤ 40 * (d : ℝ) * gradBg P ^ 2 := by nlinarith [sq_nonneg (gradBg P)]

private lemma gradEstKernel_cost (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m z : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hH_ge_F : ∀ w, scaledP P m A (fineSigma P) w ≤ 8 → scaledF P f m A (fineSigma P) w ≤ cutoffH P f m A w)
    (hH_gt8 : ∀ w, 8 < scaledP P m A (fineSigma P) w → 11 ≤ cutoffH P f m A w) :
    let a : GradIn d := (m, A, z)
    ∫ τ, (gradEstKernel P).activeCost a f τ ∂canMeasure ((gradEstKernel P).toBM a) f ≤
      ((majM0 P : ℝ) + 1) * (P.G * cutoffH1 P f m A z + radDelta P.G) := by
  intro a
  have hG0 := P.hG0; have hG1 := P.hG1; have hδ0 := radDelta_pos hG0
  let Kms := (majKernel P).comp (signStepKernel P)
  have hpres_maj := majKernel_preserves_a P a
  let Kpure := HaltingKernel.pure (d := d) (fun x : GradIn d => (x, (0 : ℕ))) (measurable_id.prodMk measurable_const)
  change ∫ τ, (Kpure.comp Kms).activeCost a f τ ∂canMeasure ((Kpure.comp Kms).toBM a) f ≤ _
  rw [HaltingKernel.expected_activeCost_comp Kpure Kms a hf]
  have hpure_zero : ∫ τ₁, Kpure.activeCost a f τ₁ ∂canMeasure (Kpure.toBM a) f = 0 := by
    have h0 : ∀ τ₁ : Transcript d 0, Kpure.activeCost a f τ₁ = 0 := fun _ => by simp [HaltingKernel.activeCost]
    simp_rw [h0]; simp
  have : IsProbabilityMeasure (canMeasure (Kpure.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have hpure_const : ∀ τ₁ : Transcript d 0,
      (∫ τ₂, Kms.activeCost (Kpure.output a τ₁) f τ₂ ∂canMeasure (Kms.toBM (Kpure.output a τ₁)) f) =
      ∫ τ₂, Kms.activeCost (a, 0) f τ₂ ∂canMeasure (Kms.toBM (a, 0)) f := fun _ => rfl
  rw [hpure_zero, zero_add]
  simp_rw [hpure_const]
  rw [integral_const, probReal_univ, one_smul]
  change ∫ τ₂, ((majKernel P).comp (signStepKernel P)).activeCost (a, 0) f τ₂
    ∂canMeasure (((majKernel P).comp (signStepKernel P)).toBM (a, 0)) f ≤ _
  rw [HaltingKernel.expected_activeCost_comp (majKernel P) (signStepKernel P) (a, 0) hf]
  have hmaj_c := majKernel_expected_activeCost_le P hf a
  have : IsProbabilityMeasure (canMeasure ((majKernel P).toBM (a, 0)) f) := isProbabilityMeasure_canMeasure _ hf
  have hsign_c : ∫ τ₁, (∫ τ₂, (signStepKernel P).activeCost ((majKernel P).output (a, 0) τ₁) f τ₂
      ∂canMeasure ((signStepKernel P).toBM ((majKernel P).output (a, 0) τ₁)) f)
      ∂canMeasure ((majKernel P).toBM (a, 0)) f ≤
      if scaledP P m A (fineSigma P) z ≤ 8 then
        scaledF P f m A (fineSigma P) z - ⨅ x : UnitBall d, f x.1
      else 1 := by
    have hpt : ∀ τ₁, (∫ τ₂, (signStepKernel P).activeCost ((majKernel P).output (a, 0) τ₁) f τ₂
        ∂canMeasure ((signStepKernel P).toBM ((majKernel P).output (a, 0) τ₁)) f) ≤
        if scaledP P m A (fineSigma P) z ≤ 8 then
          scaledF P f m A (fineSigma P) z - ⨅ x : UnitBall d, f x.1
        else 1 := fun τ₁ => by
      set o1 := (majKernel P).output (a, 0) τ₁
      have ho1 : o1 = (a, o1.2) := Prod.ext (hpres_maj τ₁) rfl
      rw [ho1]; exact signStepKernel_step_cost P hf a o1.2
    calc _ ≤ ∫ _τ₁, (if scaledP P m A (fineSigma P) z ≤ 8 then
            scaledF P f m A (fineSigma P) z - ⨅ x : UnitBall d, f x.1 else 1)
          ∂canMeasure ((majKernel P).toBM (a, 0)) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₁ =>
            integral_nonneg fun τ₂ => (signStepKernel P).activeCost_nonneg _ hf τ₂)
            (integrable_const _) (Filter.Eventually.of_forall hpt)
      _ = _ := by rw [integral_const, probReal_univ, one_smul]
  have hGH1 : P.G * cutoffH1 P f m A z = cutoffH P f m A z - radMin f P.G := by
    unfold cutoffH1; field_simp [hG0.ne']
  rw [hGH1]
  dsimp only [a] at hmaj_c
  by_cases hp8 : scaledP P m A (fineSigma P) z ≤ 8
  · simp only [hp8, ↓reduceIte] at hmaj_c hsign_c
    have hf_gap := (radMin_bounds hf hG0 hG1).2.2
    have hle_H := hH_ge_F z hp8
    have hstep_le : scaledF P f m A (fineSigma P) z - ⨅ x : UnitBall d, f x.1 ≤
        cutoffH P f m A z - radMin f P.G + radDelta P.G := by linarith
    have hm0_nn : (0 : ℝ) ≤ (majM0 P : ℝ) + 1 := by positivity
    calc _ ≤ ((majM0 P : ℝ) + 1) * (scaledF P f m A (fineSigma P) z - ⨅ x : UnitBall d, f x.1) := by
          linarith only [hmaj_c, hsign_c]
      _ ≤ ((majM0 P : ℝ) + 1) * (cutoffH P f m A z - radMin f P.G + radDelta P.G) :=
          mul_le_mul_of_nonneg_left hstep_le hm0_nn
  · simp only [hp8, ↓reduceIte] at hmaj_c hsign_c
    have hH11 := hH_gt8 z (lt_of_not_ge hp8)
    have hf_gap := (radMin_bounds hf hG0 hG1).2.2
    have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
    have hinf_le1 : ⨅ x : UnitBall d, f x.1 ≤ 1 :=
      le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
    have h10 : (1 : ℝ) ≤ cutoffH P f m A z - radMin f P.G + radDelta P.G := by linarith
    have hm0_ge1 : (1 : ℝ) ≤ (majM0 P : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) (majM0 P)]
    nlinarith only [hmaj_c, hsign_c, h10, hm0_ge1]

/-- Master Section 7.1b Theorem (`gradEstKernel_spec`, `main.tex` Eqs. `eq:read` and `eq:coupling`):
For sufficiently large universal constant `C₀_ge ≥ 500000`, on ANY `GoodFrame P f c m A` and
for EVERY `z : EuclideanSpace ℝ (Fin d)` (putting `a := (m, A, z)` and
`μ := canMeasure ((gradEstKernel P).toBM a) f` and `Z₀ τ := coupledGauss P f a I v`):
1. Exact standard normal law: `μ.map Z₀ = stdGauss d`,
2. Pointwise dimension-free coupling (`eq:coupling`): `‖D_z - ∇ H_1(z) - B_g • Z₀‖ ≤ 3 B_g`,
3. Exponentially tiny gradient bias (`eq:read` 1): `‖E[D_z] - ∇ H_1(z)‖ ≤ exp(-L² / 32)`,
4. Second moment (`eq:read` 2): `E[‖D_z‖²] ≤ 40 d B_g²`,
5. Expected active play cost (`eq:read` 3): `E[activeCost] ≤ (m_0 + 1)(G H_1(z) + δ)`. -/
theorem gradEstKernel_spec :
    ∃ C₀_ge : ℝ, 500000 ≤ C₀_ge ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_ge ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
              ∀ z : EuclideanSpace ℝ (Fin d),
                let a : GradIn d := (m, A, z)
                let μ := canMeasure ((gradEstKernel P).toBM a) f
                let out := (gradEstKernel P).output a
                let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
                  fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
                μ.map Z₀ = stdGauss d ∧
                (∀ τ, ‖(out τ).1 - cutoffH1Grad P f m A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P) ∧
                ‖(∫ τ, (out τ).1 ∂μ) - cutoffH1Grad P f m A z‖ ≤ Real.exp (-P.L ^ 2 / 32) ∧
                ∫ τ, ‖(out τ).1‖ ^ 2 ∂μ ≤ 40 * (d : ℝ) * gradBg P ^ 2 ∧
                ∫ τ, (gradEstKernel P).activeCost a f τ ∂μ ≤
                  ((majM0 P : ℝ) + 1) * (P.G * cutoffH1 P f m A z + radDelta P.G) := by
  obtain ⟨C₀_cut, hC_cut5, hcut⟩ := cutoffH_properties
  obtain ⟨C₀_sd, hC_sd5, hsd⟩ := scaled_deriv_bounds_on_sublevel
  obtain ⟨C₀_t1, _, ht1⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 8) (ε := (10 ^ 12 : ℝ)⁻¹)
    (by norm_num) (by positivity) 10 4
  let C₀_ge : ℝ := max (max C₀_cut C₀_sd) C₀_t1
  refine ⟨C₀_ge, le_trans hC_cut5 (le_trans (le_max_left _ _) (le_max_left _ _)),
    fun {d} P hC₀ {f} hf {c m} {A} hgf z => ?_⟩
  have hC_cut : C₀_cut ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_left _ _)) hC₀
  have hC_sd : C₀_sd ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_left _ _)) hC₀
  have hC_t1 : C₀_t1 ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_cut5 hC_cut) P.L_ge_C0
  have hL20 : 20 ≤ P.L := by linarith
  have hσ0 := fineSigma_pos P
  have ⟨_, hH_ge_F, hH_gt8, _, _, _, _, _, hH_gn, _⟩ := hcut P hC_cut hf hgf
  have hBc_gn : ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L := by
    have ⟨_, _, hQ_n, _⟩ := cutoffQ_fderiv_and_lipschitz P m A
    unfold cutoffBcGrad; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have := hQ_n z; unfold cutoffKp at this; linarith
  have hP_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * fineA P * P.L := fun hp8 => by
    have h1 := (hsd P hC_sd hf hgf.opNorm_le hσ0 (fineSigma_le_one P) hp8).1
    rwa [div_fineSigma_eq_fineA P] at h1
  have hF_gn : scaledP P m A (fineSigma P) z ≤ 8 → ‖scaledFGrad P f m A (fineSigma P) z‖ ≤ 12 * fineA P * P.L := fun hp8 => by
    have h1 := (hsd P hC_sd hf hgf.opNorm_le hσ0 (fineSigma_le_one P) hp8).2.1
    rwa [div_fineSigma_eq_fineA P] at h1
  have hkill := ht1 P.C₀ hC_t1 d P.hd P.G P.hG0 P.hG1
  exact ⟨gradEstKernel_law P hf hL20 hgf.opNorm_le,
    fun τ => gradEstKernel_coup P hf hL20 (hH_gn z) hBc_gn hP_gn τ,
    gradEstKernel_bias P hf hL_ge hkill hgf.opNorm_le (hH_gn z) hBc_gn hP_gn hF_gn,
    gradEstKernel_sec P hf hL20 hgf.opNorm_le (hH_gn z) hBc_gn hP_gn,
    gradEstKernel_cost P hf hH_ge_F hH_gt8⟩

end GradEstAnalysis

end ML2BCO
