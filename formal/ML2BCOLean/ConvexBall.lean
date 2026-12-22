module

public import ML2BCOLean.Spec
public import Mathlib.Analysis.Normed.Module.Convex
public import Mathlib.Topology.Bases
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Prod

@[expose] public section

/-!
# Convex Geometry on the Euclidean Unit Ball & BCO Game Preliminaries

Establishes:
- Continuous, nonexpansive Euclidean projection onto `UnitBall d`
- Contraction, interior `M / δ`-Lipschitzness, interior continuity, and countable-dense infimum
  representation for convex bounded losses on `UnitBall d`
- Trajectory recursion identities and joint measurability for `Policy`
- Regret bounds (`-T ≤ R_T ≤ T`), integrability, minimax monotonicity, trivial `≤ T` upper
  bounds, and the Bayes-to-minimax lower bound principle
-/

namespace ML2BCO

open MeasureTheory ProbabilityTheory Filter Topology
open scoped RealInnerProductSpace

section UnitBallBasics

variable {d : ℕ}

lemma mem_unitBall_iff {x : EuclideanSpace ℝ (Fin d)} : x ∈ UnitBall d ↔ ‖x‖ ≤ 1 := by
  simp [UnitBall, Metric.mem_closedBall, dist_zero_right]

lemma zero_mem_unitBall : (0 : EuclideanSpace ℝ (Fin d)) ∈ UnitBall d := by
  simp

lemma convex_unitBall : Convex ℝ (UnitBall d) :=
  convex_closedBall (0 : EuclideanSpace ℝ (Fin d)) 1

lemma smul_mem_unitBall {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d)
    {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) : t • x ∈ UnitBall d := by
  rw [mem_unitBall_iff, norm_smul, Real.norm_of_nonneg ht0]
  rw [mem_unitBall_iff] at hx
  nlinarith [norm_nonneg x]

/-- Euclidean projection onto `UnitBall d`. -/
noncomputable def projBall (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if ‖x‖ ≤ 1 then x else (‖x‖⁻¹ : ℝ) • x

lemma projBall_eq_self {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    projBall x = x := by
  rw [mem_unitBall_iff] at hx
  simp [projBall, hx]

lemma projBall_mem (x : EuclideanSpace ℝ (Fin d)) : projBall x ∈ UnitBall d := by
  rw [mem_unitBall_iff]
  unfold projBall
  split_ifs with h
  · exact h
  · push Not at h
    have hpos : 0 < ‖x‖ := lt_trans zero_lt_one h
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_mul_cancel₀ hpos.ne']

lemma continuous_projBall : Continuous (projBall (d := d)) := by
  have heq : (projBall (d := d)) = fun x => (max (1 : ℝ) ‖x‖)⁻¹ • x := by
    ext x
    unfold projBall
    split_ifs with h
    · simp [max_eq_left h]
    · push Not at h
      simp [max_eq_right h.le]
  rw [heq]
  exact Continuous.smul (f := fun x : EuclideanSpace ℝ (Fin d) => (max (1 : ℝ) ‖x‖)⁻¹) (g := id)
    (Continuous.inv₀ (continuous_const.max continuous_norm) fun x => by
      have : (1 : ℝ) ≤ max 1 ‖x‖ := le_max_left _ _
      linarith)
    continuous_id

lemma measurable_projBall : Measurable (projBall (d := d)) :=
  continuous_projBall.measurable

lemma norm_projBall_sub_le {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d)
    (y : EuclideanSpace ℝ (Fin d)) : ‖projBall y - x‖ ≤ ‖y - x‖ := by
  unfold projBall
  split_ifs with hy
  · exact le_rfl
  · push Not at hy
    rw [mem_unitBall_iff] at hx
    have hpos : 0 < ‖y‖ := lt_trans zero_lt_one hy
    have hsq : ‖(‖y‖⁻¹ : ℝ) • y - x‖ ^ 2 ≤ ‖y - x‖ ^ 2 := by
      rw [norm_sub_sq_real, norm_sub_sq_real]
      have hunit : ‖(‖y‖⁻¹ : ℝ) • y‖ = 1 := by
        rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_mul_cancel₀ hpos.ne']
      rw [hunit, real_inner_smul_left]
      have hcs : inner ℝ y x ≤ ‖y‖ * ‖x‖ := real_inner_le_norm y x
      have hcs' : inner ℝ y x ≤ ‖y‖ := le_trans hcs (mul_le_of_le_one_right hpos.le hx)
      have hdiff : (‖y‖ ^ 2 - 2 * inner ℝ y x + ‖x‖ ^ 2) -
          (1 ^ 2 - 2 * (‖y‖⁻¹ * inner ℝ y x) + ‖x‖ ^ 2) =
          (‖y‖ - 1) * (‖y‖ + 1 - 2 * (inner ℝ y x / ‖y‖)) := by
        field_simp [hpos.ne']
        ring
      have hquot : inner ℝ y x / ‖y‖ ≤ 1 := (div_le_one hpos).mpr hcs'
      have hnonneg : 0 ≤ (‖y‖ - 1) * (‖y‖ + 1 - 2 * (inner ℝ y x / ‖y‖)) := by
        apply mul_nonneg <;> linarith
      linarith
    nlinarith [norm_nonneg ((‖y‖⁻¹ : ℝ) • y - x), norm_nonneg (y - x)]

lemma norm_projBall_sub_sq_le {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d)
    (y : EuclideanSpace ℝ (Fin d)) : ‖projBall y - x‖ ^ 2 ≤ ‖y - x‖ ^ 2 := by
  have h := norm_projBall_sub_le hx y
  nlinarith [norm_nonneg (projBall y - x), norm_nonneg (y - x)]

end UnitBallBasics

section ConvexProperties

variable {d : ℕ}

/-- Contraction toward zero increases a convex `[0, M]`-valued function by at most `δ * M`. -/
lemma convex_contraction_le {f : EuclideanSpace ℝ (Fin d) → ℝ} {M : ℝ}
    (hconv : ConvexOn ℝ (UnitBall d) f)
    (hbound : ∀ x ∈ UnitBall d, 0 ≤ f x ∧ f x ≤ M)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d)
    {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    f ((1 - δ) • x) ≤ f x + δ * M := by
  have h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ UnitBall d := zero_mem_unitBall
  have hc := hconv.2 hx h0 (by linarith : 0 ≤ 1 - δ) hδ0 (by ring : (1 - δ) + δ = 1)
  simp only [smul_zero, add_zero, smul_eq_mul] at hc
  have hfx0 : 0 ≤ f x := (hbound x hx).1
  have hf0M : f 0 ≤ M := (hbound 0 h0).2
  nlinarith

/-- Interior `M / δ`-Lipschitz bound for convex `[0, M]`-valued functions on `UnitBall d`. -/
lemma convex_lipschitz_on_shrunkBall {f : EuclideanSpace ℝ (Fin d) → ℝ} {M : ℝ}
    (hconv : ConvexOn ℝ (UnitBall d) f)
    (hbound : ∀ x ∈ UnitBall d, 0 ≤ f x ∧ f x ≤ M)
    {δ : ℝ} (hδ0 : 0 < δ)
    {x y : EuclideanSpace ℝ (Fin d)}
    (hx : ‖x‖ ≤ 1 - δ) (hy : ‖y‖ ≤ 1 - δ) :
    |f x - f y| ≤ (M / δ) * ‖x - y‖ := by
  have hM0 : 0 ≤ M := le_trans (hbound 0 zero_mem_unitBall).1 (hbound 0 zero_mem_unitBall).2
  have hhalf : ∀ u v : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 - δ → ‖v‖ ≤ 1 - δ →
      f v - f u ≤ (M / δ) * ‖v - u‖ := by
    intro u v hu hv
    by_cases huv : v = u
    · subst huv
      simp
    · set r : ℝ := ‖v - u‖ with hr_def
      have hr : 0 < r := norm_pos_iff.mpr (sub_ne_zero.mpr huv)
      set z : EuclideanSpace ℝ (Fin d) := v + (δ / r) • (v - u)
      have hz : z ∈ UnitBall d := by
        rw [mem_unitBall_iff]
        calc ‖v + (δ / r) • (v - u)‖
            ≤ ‖v‖ + ‖(δ / r) • (v - u)‖ := norm_add_le _ _
          _ = ‖v‖ + (δ / r) * r := by
              rw [norm_smul, Real.norm_of_nonneg (div_nonneg hδ0.le hr.le), hr_def]
          _ = ‖v‖ + δ := by rw [div_mul_cancel₀ _ hr.ne']
          _ ≤ (1 - δ) + δ := by linarith
          _ = 1 := by ring
      have hu_mem : u ∈ UnitBall d := by rw [mem_unitBall_iff]; linarith
      have hrδ : 0 < r + δ := by linarith
      have hv_comb : v = (δ / (r + δ)) • u + (r / (r + δ)) • z := by
        dsimp [z]
        rw [smul_add, smul_smul, smul_sub]
        have h1 : r / (r + δ) * (δ / r) = δ / (r + δ) := by
          field_simp [hr.ne', hrδ.ne']
        rw [h1]
        have h2 : (δ / (r + δ)) • u + ((r / (r + δ)) • v + ((δ / (r + δ)) • v - (δ / (r + δ)) • u))
            = (r / (r + δ) + δ / (r + δ)) • v := by
          rw [add_smul]
          abel
        rw [h2]
        have h3 : r / (r + δ) + δ / (r + δ) = 1 := by field_simp [hrδ.ne']
        rw [h3, one_smul]
      have hconv_v := hconv.2 hu_mem hz (div_nonneg hδ0.le hrδ.le) (div_nonneg hr.le hrδ.le)
        (by field_simp [hrδ.ne']; ring)
      rw [← hv_comb] at hconv_v
      simp only [smul_eq_mul] at hconv_v
      have hdiff : f v - f u ≤ (r / (r + δ)) * (f z - f u) := by
        have hcomb : δ / (r + δ) = 1 - r / (r + δ) := by field_simp [hrδ.ne']; ring
        rw [hcomb] at hconv_v
        linarith
      have hfz : f z - f u ≤ M := by
        linarith [(hbound z hz).2, (hbound u hu_mem).1]
      have hratio : r / (r + δ) ≤ r / δ := by
        exact div_le_div_of_nonneg_left hr.le hδ0 (by linarith)
      calc f v - f u
          ≤ (r / (r + δ)) * (f z - f u) := hdiff
        _ ≤ (r / (r + δ)) * M := by exact mul_le_mul_of_nonneg_left hfz (div_nonneg hr.le hrδ.le)
        _ ≤ (r / δ) * M := by exact mul_le_mul_of_nonneg_right hratio hM0
        _ = (M / δ) * r := by ring
  rw [abs_le]
  constructor
  · have h1 := hhalf x y hx hy
    rw [norm_sub_rev] at h1
    linarith
  · exact hhalf y x hy hx

/-- Every convex `[0, M]`-valued function on `UnitBall d` is continuous on the open unit ball. -/
lemma convex_continuousOn_openBall {f : EuclideanSpace ℝ (Fin d) → ℝ} {M : ℝ}
    (hconv : ConvexOn ℝ (UnitBall d) f)
    (hbound : ∀ x ∈ UnitBall d, 0 ≤ f x ∧ f x ≤ M) :
    ContinuousOn f (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) := by
  rw [Metric.continuousOn_iff]
  intro x hx ε hε
  rw [Metric.mem_ball, dist_zero_right] at hx
  have hM0 : 0 ≤ M := le_trans (hbound 0 zero_mem_unitBall).1 (hbound 0 zero_mem_unitBall).2
  set δ : ℝ := (1 - ‖x‖) / 2
  have hδ0 : 0 < δ := by dsimp [δ]; linarith
  set r : ℝ := min δ (ε * δ / (M + 1))
  have hr0 : 0 < r := lt_min hδ0 (div_pos (mul_pos hε hδ0) (by linarith))
  refine ⟨r, hr0, ?_⟩
  intro y _ hxy
  rw [Real.dist_eq]
  rw [dist_eq_norm] at hxy
  have hx_le : ‖x‖ ≤ 1 - δ := by dsimp [δ]; linarith
  have hy_le : ‖y‖ ≤ 1 - δ := by
    have htr : ‖y‖ ≤ ‖y - x‖ + ‖x‖ := by
      simpa [sub_add_cancel] using norm_add_le (y - x) x
    have hxy_δ : ‖y - x‖ < δ := lt_of_lt_of_le hxy (min_le_left _ _)
    dsimp [δ] at *
    linarith
  have hlip := convex_lipschitz_on_shrunkBall hconv hbound hδ0 hy_le hx_le
  have hxy2 : ‖y - x‖ < ε * δ / (M + 1) := lt_of_lt_of_le hxy (min_le_right _ _)
  calc |f y - f x|
      ≤ (M / δ) * ‖y - x‖ := hlip
    _ ≤ ((M + 1) / δ) * ‖y - x‖ := by
        apply mul_le_mul_of_nonneg_right
        · exact div_le_div_of_nonneg_right (by linarith) hδ0.le
        · exact norm_nonneg _
    _ < ((M + 1) / δ) * (ε * δ / (M + 1)) := by
        exact mul_lt_mul_of_pos_left hxy2 (div_pos (by linarith) hδ0)
    _ = ε := by field_simp [hδ0.ne', (show M + 1 ≠ 0 by linarith)]

/-- A fixed countable dense sequence inside the open unit ball `Metric.ball 0 1`. -/
noncomputable def openBallDenseSeq (d : ℕ) : ℕ → EuclideanSpace ℝ (Fin d) :=
  letI : Nonempty (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
    ⟨⟨0, by simp [Metric.mem_ball]⟩⟩
  fun n => (TopologicalSpace.denseSeq (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) n).1

lemma openBallDenseSeq_mem (d n : ℕ) :
    openBallDenseSeq d n ∈ Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1 := by
  let _ : Nonempty (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
    ⟨⟨0, by simp [Metric.mem_ball]⟩⟩
  exact (TopologicalSpace.denseSeq (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) n).2

lemma openBallDenseSeq_mem_unitBall (d n : ℕ) :
    openBallDenseSeq d n ∈ UnitBall d :=
  Metric.ball_subset_closedBall (openBallDenseSeq_mem d n)

/-- For any convex `[0, M]`-valued function on `UnitBall d`, its infimum over `UnitBall d` equals
its infimum over the fixed countable dense sequence `openBallDenseSeq d`. -/
lemma iInf_unitBall_eq_denseSeq {f : EuclideanSpace ℝ (Fin d) → ℝ} {M : ℝ}
    (hconv : ConvexOn ℝ (UnitBall d) f)
    (hbound : ∀ x ∈ UnitBall d, 0 ≤ f x ∧ f x ≤ M) :
    (⨅ x : UnitBall d, f x.1) = ⨅ n : ℕ, f (openBallDenseSeq d n) := by
  have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
  have hbdd_ball : BddBelow (Set.range fun x : UnitBall d => f x.1) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨x, rfl⟩
    exact (hbound x.1 x.2).1
  have hbdd_seq : BddBelow (Set.range fun n : ℕ => f (openBallDenseSeq d n)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨n, rfl⟩
    exact (hbound _ (openBallDenseSeq_mem_unitBall d n)).1
  apply le_antisymm
  · apply le_ciInf
    intro n
    exact ciInf_le hbdd_ball ⟨openBallDenseSeq d n, openBallDenseSeq_mem_unitBall d n⟩
  · apply le_of_forall_pos_le_add
    intro ε hε
    have hM0 : 0 ≤ M := le_trans (hbound 0 zero_mem_unitBall).1 (hbound 0 zero_mem_unitBall).2
    have hex : ∃ x : UnitBall d, f x.1 < (⨅ y : UnitBall d, f y.1) + ε / 3 := by
      have hlt : (⨅ y : UnitBall d, f y.1) < (⨅ y : UnitBall d, f y.1) + ε / 3 := by linarith
      obtain ⟨_, ⟨x, rfl⟩, hx⟩ := exists_lt_of_csInf_lt (Set.range_nonempty _) hlt
      exact ⟨x, hx⟩
    obtain ⟨x, hx⟩ := hex
    set δ : ℝ := min (1 / 2 : ℝ) (ε / (3 * (M + 1)))
    have hδ0 : 0 < δ := lt_min (by norm_num) (div_pos hε (by linarith))
    have hδ1 : δ ≤ 1 / 2 := min_le_left _ _
    set x' : EuclideanSpace ℝ (Fin d) := (1 - δ) • x.1
    have hx'_open : x' ∈ Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1 := by
      rw [Metric.mem_ball, dist_zero_right, norm_smul, Real.norm_of_nonneg (by linarith)]
      have hx1 : ‖x.1‖ ≤ 1 := mem_unitBall_iff.mp x.2
      nlinarith [norm_nonneg x.1]
    have hfx' : f x' ≤ f x.1 + ε / 3 := by
      have hc := convex_contraction_le hconv hbound x.2 hδ0.le (by linarith)
      have hδM : δ * M ≤ ε / 3 := by
        have hδe : δ ≤ ε / (3 * (M + 1)) := min_le_right _ _
        calc δ * M ≤ (ε / (3 * (M + 1))) * M := mul_le_mul_of_nonneg_right hδe hM0
          _ ≤ (ε / (3 * (M + 1))) * (M + 1) := by
              apply mul_le_mul_of_nonneg_left (by linarith)
              exact div_nonneg hε.le (by linarith)
          _ = ε / 3 := by field_simp [(show M + 1 ≠ 0 by linarith)]
      linarith
    have hcont := (Metric.continuousOn_iff.mp (convex_continuousOn_openBall hconv hbound))
      x' hx'_open (ε / 3) (by linarith)
    obtain ⟨r, hr0, hr⟩ := hcont
    let _ : Nonempty (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
      ⟨⟨0, by simp [Metric.mem_ball]⟩⟩
    have hdense := TopologicalSpace.denseRange_denseSeq
      (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)
    have hopen : IsOpen {z : Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1 |
        dist z ⟨x', hx'_open⟩ < r} :=
      isOpen_lt (continuous_id.dist continuous_const) continuous_const
    have hne_open : ({z : Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1 |
        dist z ⟨x', hx'_open⟩ < r}).Nonempty :=
      ⟨⟨x', hx'_open⟩, by simp [hr0]⟩
    obtain ⟨n, hn⟩ := hdense.exists_mem_open hopen hne_open
    have hdist : dist (openBallDenseSeq d n) x' < r := hn
    have hclose := hr (openBallDenseSeq d n) (openBallDenseSeq_mem d n) hdist
    rw [Real.dist_eq] at hclose
    have hfn_le : f (openBallDenseSeq d n) < f x' + ε / 3 := by
      linarith [(abs_lt.mp hclose).2]
    have hinf_le : (⨅ k : ℕ, f (openBallDenseSeq d k)) ≤ f (openBallDenseSeq d n) :=
      ciInf_le hbdd_seq n
    linarith

end ConvexProperties

section TrajectoryAndMeasurability

variable {d T : ℕ}

lemma playPrefix_eq_of_lt (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) :
    ∀ (m n : ℕ) (hm : m ≤ n) (hn : n ≤ T) (i : Fin m),
      playPrefix π f s n hn ⟨i.1, Nat.lt_of_lt_of_le i.2 hm⟩ =
      playPrefix π f s m (Nat.le_trans hm hn) i := by
  intro m n hm
  induction n with
  | zero =>
    intro hn i
    have hm0 : m = 0 := Nat.le_zero.mp hm
    subst hm0
    exact Fin.elim0 i
  | succ n ih =>
    intro hn i
    by_cases hmn : m = n + 1
    · subst hmn
      rfl
    · have hm' : m ≤ n := Nat.le_of_lt_succ (Nat.lt_of_le_of_ne hm hmn)
      have hi' : i.1 < n := Nat.lt_of_lt_of_le i.2 hm'
      simp only [playPrefix, dite_eq_left hi']
      exact ih hm' (Nat.le_of_succ_le hn) i

lemma playPrefix_last (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) :
    playPrefix π f s (t.1 + 1) t.2 ⟨t.1, Nat.lt_succ_self _⟩ =
      (π.choose t s (playPrefix π f s t.1 (Nat.le_of_lt t.2)),
       f t (π.choose t s (playPrefix π f s t.1 (Nat.le_of_lt t.2)))) := by
  simp [playPrefix]

lemma playAction_eq (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) :
    playAction π f s t = π.choose t s (playPrefix π f s t.1 (Nat.le_of_lt t.2)) := by
  unfold playAction
  have h := playPrefix_eq_of_lt π f s (t.1 + 1) T t.2 le_rfl ⟨t.1, Nat.lt_succ_self _⟩
  rw [h, playPrefix_last]

lemma playObs_eq (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) :
    playObs π f s t = f t (playAction π f s t) := by
  unfold playObs playAction
  have h := playPrefix_eq_of_lt π f s (t.1 + 1) T t.2 le_rfl ⟨t.1, Nat.lt_succ_self _⟩
  rw [h, playPrefix_last]

lemma playAction_mem (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) :
    playAction π f s t ∈ UnitBall d := by
  rw [playAction_eq]
  exact π.choose_mem t s _

lemma histPrefix_eq_of_lt (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) :
    ∀ (m n : ℕ) (hm : m ≤ n) (hn : n ≤ T) (i : Fin m),
      histPrefix π s z n hn ⟨i.1, Nat.lt_of_lt_of_le i.2 hm⟩ =
      histPrefix π s z m (Nat.le_trans hm hn) i := by
  intro m n hm
  induction n with
  | zero =>
    intro hn i
    have hm0 : m = 0 := Nat.le_zero.mp hm
    subst hm0
    exact Fin.elim0 i
  | succ n ih =>
    intro hn i
    by_cases hmn : m = n + 1
    · subst hmn
      rfl
    · have hm' : m ≤ n := Nat.le_of_lt_succ (Nat.lt_of_le_of_ne hm hmn)
      have hi' : i.1 < n := Nat.lt_of_lt_of_le i.2 hm'
      simp only [histPrefix, dite_eq_left hi']
      exact ih hm' (Nat.le_of_succ_le hn) i

lemma histPrefix_last (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) (t : Fin T) :
    histPrefix π s z (t.1 + 1) t.2 ⟨t.1, Nat.lt_succ_self _⟩ =
      (π.choose t s (histPrefix π s z t.1 (Nat.le_of_lt t.2)), z t) := by
  simp [histPrefix]

lemma histAction_eq (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) (t : Fin T) :
    histAction π s z t = π.choose t s (histPrefix π s z t.1 (Nat.le_of_lt t.2)) := by
  unfold histAction
  have h := histPrefix_eq_of_lt π s z (t.1 + 1) T t.2 le_rfl ⟨t.1, Nat.lt_succ_self _⟩
  rw [h, histPrefix_last]

lemma histAction_mem (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) (t : Fin T) :
    histAction π s z t ∈ UnitBall d := by
  rw [histAction_eq]
  exact π.choose_mem t s _

lemma histPrefix_congr_lt (π : Policy d T) (s : π.Seed) {z₁ z₂ : Fin T → ℝ} :
    ∀ (n : ℕ) (hn : n ≤ T),
      (∀ t : Fin T, t.1 < n → z₁ t = z₂ t) →
      histPrefix π s z₁ n hn = histPrefix π s z₂ n hn := by
  intro n
  induction n with
  | zero =>
    intro hn _
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro hn hcongr
    have hprev := ih (Nat.le_of_succ_le hn) (fun t ht => hcongr t (Nat.lt_succ_of_lt ht))
    funext i
    simp only [histPrefix]
    split_ifs with hi
    · exact congrFun hprev ⟨i.1, hi⟩
    · rw [hprev, hcongr ⟨n, hn⟩ (Nat.lt_succ_self n)]

lemma histAction_congr_lt (π : Policy d T) (s : π.Seed) {z₁ z₂ : Fin T → ℝ} (t : Fin T)
    (h : ∀ i : Fin T, i.1 < t.1 → z₁ i = z₂ i) :
    histAction π s z₁ t = histAction π s z₂ t := by
  rw [histAction_eq, histAction_eq, histPrefix_congr_lt π s t.1 (Nat.le_of_lt t.2) h]

lemma histPrefix_eq_playPrefix (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) :
    ∀ (n : ℕ) (hn : n ≤ T),
      histPrefix π s (playObs π f s) n hn = playPrefix π f s n hn := by
  intro n
  induction n with
  | zero =>
    intro hn
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    intro hn
    have hprev := ih (Nat.le_of_succ_le hn)
    funext i
    simp only [histPrefix, playPrefix]
    split_ifs with hi
    · exact congrFun hprev ⟨i.1, hi⟩
    · rw [hprev]
      congr 1
      have hobs := playObs_eq π f s ⟨n, hn⟩
      rw [playAction_eq] at hobs
      exact hobs

lemma histAction_playObs (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) :
    histAction π s (playObs π f s) t = playAction π f s t := by
  rw [histAction_eq, histPrefix_eq_playPrefix, playAction_eq]

lemma measurable_playPrefix_joint {Ω : Type*} [MeasurableSpace Ω]
    (π : Policy d T) (f : Ω → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hf : ∀ t : Fin T, Measurable (fun p : Ω × EuclideanSpace ℝ (Fin d) => f p.1 t p.2)) :
    letI := π.measSeed
    ∀ (n : ℕ) (hn : n ≤ T),
      Measurable (fun p : π.Seed × Ω => playPrefix π (f p.2) p.1 n hn) := by
  let _ := π.measSeed
  intro n
  induction n with
  | zero =>
    intro hn
    rw [measurable_pi_iff]
    intro i
    exact Fin.elim0 i
  | succ n ih =>
    intro hn
    have hprev := ih (Nat.le_of_succ_le hn)
    have ht_meas : Measurable (fun p : π.Seed × Ω =>
        π.choose ⟨n, hn⟩ p.1 (playPrefix π (f p.2) p.1 n (Nat.le_of_succ_le hn))) :=
      (π.choose_measurable ⟨n, hn⟩).comp (measurable_fst.prodMk hprev)
    have hobs_meas : Measurable (fun p : π.Seed × Ω =>
        f p.2 ⟨n, hn⟩ (π.choose ⟨n, hn⟩ p.1
          (playPrefix π (f p.2) p.1 n (Nat.le_of_succ_le hn)))) :=
      (hf ⟨n, hn⟩).comp (measurable_snd.prodMk ht_meas)
    rw [measurable_pi_iff]
    intro i
    simp only [playPrefix]
    by_cases hi : i.1 < n
    · simp only [dite_eq_left hi]
      exact (measurable_pi_apply ⟨i.1, hi⟩).comp hprev
    · simp only [dite_eq_right hi]
      exact ht_meas.prodMk hobs_meas

lemma measurable_playAction_joint {Ω : Type*} [MeasurableSpace Ω]
    (π : Policy d T) (f : Ω → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hf : ∀ t : Fin T, Measurable (fun p : Ω × EuclideanSpace ℝ (Fin d) => f p.1 t p.2))
    (t : Fin T) :
    letI := π.measSeed
    Measurable (fun p : π.Seed × Ω => playAction π (f p.2) p.1 t) := by
  let _ := π.measSeed
  exact measurable_fst.comp
    ((measurable_pi_apply t).comp (measurable_playPrefix_joint π f hf T le_rfl))

lemma measurable_playObs_joint {Ω : Type*} [MeasurableSpace Ω]
    (π : Policy d T) (f : Ω → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hf : ∀ t : Fin T, Measurable (fun p : Ω × EuclideanSpace ℝ (Fin d) => f p.1 t p.2))
    (t : Fin T) :
    letI := π.measSeed
    Measurable (fun p : π.Seed × Ω => playObs π (f p.2) p.1 t) := by
  let _ := π.measSeed
  exact measurable_snd.comp
    ((measurable_pi_apply t).comp (measurable_playPrefix_joint π f hf T le_rfl))

lemma measurable_playAction (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hf : ∀ t, Measurable (f t)) (t : Fin T) :
    letI := π.measSeed
    Measurable (fun s : π.Seed => playAction π f s t) := by
  let _ := π.measSeed
  have h := measurable_playAction_joint (Ω := Unit) π (fun _ => f)
    (fun s => (hf s).comp measurable_snd) t
  exact h.comp (measurable_id.prodMk (measurable_const (a := ())))

lemma measurable_histPrefix (π : Policy d T) :
    letI := π.measSeed
    ∀ (n : ℕ) (hn : n ≤ T),
      Measurable (fun p : π.Seed × (Fin T → ℝ) => histPrefix π p.1 p.2 n hn) := by
  let _ := π.measSeed
  intro n
  induction n with
  | zero =>
    intro hn
    rw [measurable_pi_iff]
    intro i
    exact Fin.elim0 i
  | succ n ih =>
    intro hn
    have hprev := ih (Nat.le_of_succ_le hn)
    have ht_meas : Measurable (fun p : π.Seed × (Fin T → ℝ) =>
        π.choose ⟨n, hn⟩ p.1 (histPrefix π p.1 p.2 n (Nat.le_of_succ_le hn))) :=
      (π.choose_measurable ⟨n, hn⟩).comp (measurable_fst.prodMk hprev)
    rw [measurable_pi_iff]
    intro i
    simp only [histPrefix]
    by_cases hi : i.1 < n
    · simp only [dite_eq_left hi]
      exact (measurable_pi_apply ⟨i.1, hi⟩).comp hprev
    · simp only [dite_eq_right hi]
      exact ht_meas.prodMk ((measurable_pi_apply (⟨n, hn⟩ : Fin T)).comp measurable_snd)

lemma measurable_histAction (π : Policy d T) (t : Fin T) :
    letI := π.measSeed
    Measurable (fun p : π.Seed × (Fin T → ℝ) => histAction π p.1 p.2 t) := by
  let _ := π.measSeed
  exact measurable_fst.comp ((measurable_pi_apply t).comp (measurable_histPrefix π T le_rfl))

end TrajectoryAndMeasurability

section RegretAndMinimax

variable {d T : ℕ}

lemma sum_loss_convexOn {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : ∀ t, ConvexOn ℝ (UnitBall d) (f t)) :
    ConvexOn ℝ (UnitBall d) (fun x => ∑ t : Fin T, f t x) := by
  refine ⟨convex_unitBall, ?_⟩
  intro x hx y hy a b ha hb hab
  simp only [Finset.smul_sum]
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun t _ => (hf t).2 hx hy ha hb hab

lemma sum_loss_range {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : ∀ t, ∀ x ∈ UnitBall d, 0 ≤ f t x ∧ f t x ≤ 1)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    0 ≤ (∑ t : Fin T, f t x) ∧ (∑ t : Fin T, f t x) ≤ (T : ℝ) := by
  constructor
  · exact Finset.sum_nonneg fun t _ => (hf t x hx).1
  · calc ∑ t : Fin T, f t x
        ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => (hf t x hx).2
      _ = (T : ℝ) := by simp

lemma iInf_sum_loss_range {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : ∀ t, ∀ x ∈ UnitBall d, 0 ≤ f t x ∧ f t x ≤ 1) :
    0 ≤ (⨅ x : UnitBall d, ∑ t : Fin T, f t x.1) ∧
    (⨅ x : UnitBall d, ∑ t : Fin T, f t x.1) ≤ (T : ℝ) := by
  have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
  have hbdd : BddBelow (Set.range fun x : UnitBall d => ∑ t : Fin T, f t x.1) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨x, rfl⟩
    exact (sum_loss_range hf x.2).1
  constructor
  · exact le_ciInf fun x => (sum_loss_range hf x.2).1
  · exact le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (sum_loss_range hf zero_mem_unitBall).2

lemma staticRegret_bounds {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ}
    {Y : Fin T → EuclideanSpace ℝ (Fin d)}
    (hf : ∀ t, ∀ x ∈ UnitBall d, 0 ≤ f t x ∧ f t x ≤ 1)
    (hY : ∀ t, Y t ∈ UnitBall d) :
    -(T : ℝ) ≤ staticRegret f Y ∧ staticRegret f Y ≤ (T : ℝ) := by
  unfold staticRegret
  have hsum0 : 0 ≤ ∑ t : Fin T, f t (Y t) :=
    Finset.sum_nonneg fun t _ => (hf t (Y t) (hY t)).1
  have hsumT : (∑ t : Fin T, f t (Y t)) ≤ (T : ℝ) := by
    calc ∑ t : Fin T, f t (Y t)
        ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => (hf t (Y t) (hY t)).2
      _ = (T : ℝ) := by simp
  have hinf := iInf_sum_loss_range hf
  constructor <;> linarith

lemma measurable_iInf_sum_loss {Ω : Type*} [MeasurableSpace Ω]
    (f : Ω → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hf_meas : ∀ t, Measurable (fun p : Ω × EuclideanSpace ℝ (Fin d) => f p.1 t p.2))
    (hf_conv : ∀ ω t, ConvexOn ℝ (UnitBall d) (f ω t))
    (hf_range : ∀ ω t, ∀ x ∈ UnitBall d, 0 ≤ f ω t x ∧ f ω t x ≤ 1) :
    Measurable (fun ω => ⨅ x : UnitBall d, ∑ t : Fin T, f ω t x.1) := by
  have heq : (fun ω => ⨅ x : UnitBall d, ∑ t : Fin T, f ω t x.1) =
      fun ω => ⨅ n : ℕ, ∑ t : Fin T, f ω t (openBallDenseSeq d n) := by
    funext ω
    exact iInf_unitBall_eq_denseSeq (sum_loss_convexOn (hf_conv ω))
      (fun x hx => sum_loss_range (hf_range ω) hx)
  rw [heq]
  apply Measurable.iInf
  intro n
  apply Finset.measurable_sum
  intro t _
  exact (hf_meas t).comp (measurable_id.prodMk measurable_const)

lemma integrable_staticRegret_oblivious (π : Policy d T)
    {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsObliviousSeq f) :
    letI := π.measSeed
    Integrable (fun s => staticRegret f (playAction π f s)) π.seedLaw := by
  let _ := π.measSeed
  let _ := π.isProb
  have hmeas : Measurable (fun s => staticRegret f (playAction π f s)) := by
    unfold staticRegret
    apply Measurable.sub
    · apply Finset.measurable_sum
      intro t _
      exact (hf t).1.comp (measurable_playAction π f (fun s => (hf s).1) t)
    · exact measurable_const
  refine Integrable.of_bound hmeas.aestronglyMeasurable (T : ℝ) ?_
  filter_upwards with s
  rw [Real.norm_eq_abs, abs_le]
  exact staticRegret_bounds (fun t => (hf t).2.2) (playAction_mem π f s)

lemma expectedObliviousRegret_bounds (π : Policy d T)
    {f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsObliviousSeq f) :
    -(T : ℝ) ≤ expectedObliviousRegret π f ∧ expectedObliviousRegret π f ≤ (T : ℝ) := by
  let _ := π.measSeed
  let _ := π.isProb
  have hint := integrable_staticRegret_oblivious π hf
  unfold expectedObliviousRegret
  constructor
  · calc -(T : ℝ) = ∫ _ : π.Seed, (-(T : ℝ)) ∂π.seedLaw := by simp
      _ ≤ ∫ s, staticRegret f (playAction π f s) ∂π.seedLaw :=
          integral_mono (integrable_const _) hint fun s =>
            (staticRegret_bounds (fun t => (hf t).2.2) (playAction_mem π f s)).1
  · calc ∫ s, staticRegret f (playAction π f s) ∂π.seedLaw
        ≤ ∫ _ : π.Seed, (T : ℝ) ∂π.seedLaw :=
          integral_mono hint (integrable_const _) fun s =>
            (staticRegret_bounds (fun t => (hf t).2.2) (playAction_mem π f s)).2
      _ = (T : ℝ) := by simp

lemma integrable_staticRegret_stochastic (π : Policy d T) (D : LossLaw d) :
    letI := π.measSeed
    letI := D.measSample
    letI := π.isProb
    letI := D.isProb
    Integrable (fun p : π.Seed × (Fin T → D.Sample) =>
      staticRegret (fun t => D.loss (p.2 t)) (playAction π (fun t => D.loss (p.2 t)) p.1))
      (π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law)) := by
  let _ := π.measSeed
  let _ := D.measSample
  let _ := π.isProb
  let _ := D.isProb
  have hf_joint : ∀ t : Fin T,
      Measurable (fun q : (Fin T → D.Sample) × EuclideanSpace ℝ (Fin d) => D.loss (q.1 t) q.2) :=
    fun t => show Measurable (Function.uncurry D.loss ∘
        fun q : (Fin T → D.Sample) × EuclideanSpace ℝ (Fin d) => (q.1 t, q.2)) from
      D.loss_measurable.comp (((measurable_pi_apply t).comp measurable_fst).prodMk measurable_snd)
  have h1 : Measurable (fun p : π.Seed × (Fin T → D.Sample) =>
      ∑ t : Fin T, D.loss (p.2 t) (playAction π (fun s => D.loss (p.2 s)) p.1 t)) := by
    apply Finset.measurable_sum
    intro t _
    exact (hf_joint t).comp (measurable_snd.prodMk
      (measurable_playAction_joint π (fun ω s => D.loss (ω s)) hf_joint t))
  have h2 : Measurable (fun ω : Fin T → D.Sample =>
      ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (ω t) x.1) :=
    measurable_iInf_sum_loss (Ω := Fin T → D.Sample) (fun ω t => D.loss (ω t)) hf_joint
      (fun ω t => D.loss_convex (ω t)) (fun ω t => D.loss_range (ω t))
  have hmeas : Measurable (fun p : π.Seed × (Fin T → D.Sample) =>
      staticRegret (fun t => D.loss (p.2 t)) (playAction π (fun t => D.loss (p.2 t)) p.1)) :=
    h1.sub (h2.comp measurable_snd)
  refine ⟨hmeas.aestronglyMeasurable, HasFiniteIntegral.of_bounded (C := (T : ℝ)) ?_⟩
  filter_upwards with p
  rw [Real.norm_eq_abs, abs_le]
  exact staticRegret_bounds (fun t => D.loss_range (p.2 t))
    (playAction_mem π (fun t => D.loss (p.2 t)) p.1)

lemma expectedStochasticRegret_bounds (π : Policy d T) (D : LossLaw d) :
    -(T : ℝ) ≤ expectedStochasticRegret π D ∧ expectedStochasticRegret π D ≤ (T : ℝ) := by
  let _ := π.measSeed
  let _ := D.measSample
  let _ := π.isProb
  let _ := D.isProb
  have hint := integrable_staticRegret_stochastic π D
  unfold expectedStochasticRegret
  constructor
  · calc -(T : ℝ) = ∫ _ : π.Seed × (Fin T → D.Sample), (-(T : ℝ))
          ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law)) := by simp
      _ ≤ _ := integral_mono (integrable_const _) hint fun p =>
          (staticRegret_bounds (fun t => D.loss_range (p.2 t))
            (playAction_mem π (fun t => D.loss (p.2 t)) p.1)).1
  · calc _ ≤ ∫ _ : π.Seed × (Fin T → D.Sample), (T : ℝ)
          ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law)) :=
          integral_mono hint (integrable_const _) fun p =>
            (staticRegret_bounds (fun t => D.loss_range (p.2 t))
              (playAction_mem π (fun t => D.loss (p.2 t)) p.1)).2
      _ = (T : ℝ) := by simp

/-- The trivial deterministic policy that always plays `0 ∈ UnitBall d`. -/
noncomputable def constZeroPolicy (d T : ℕ) : Policy d T where
  Seed := Unit
  measSeed := inferInstance
  seedLaw := Measure.dirac ()
  isProb := inferInstance
  choose := fun _ _ _ => 0
  choose_mem := fun _ _ _ => zero_mem_unitBall
  choose_measurable := fun _ => measurable_const

/-- The constant-zero loss sequence is restricted oblivious (convex, `[0,1]`, `1/8`-Lip, min at `0`). -/
lemma isRestrictedObliviousSeq_zero :
    IsRestrictedObliviousSeq (fun (_ : Fin T) (_ : EuclideanSpace ℝ (Fin d)) => (0 : ℝ)) := by
  refine ⟨fun _ => ⟨measurable_const, convexOn_const 0 convex_unitBall, fun _ _ => by norm_num⟩,
    fun _ x _ y _ => by simp only [sub_self, abs_zero]; positivity,
    ⟨0, zero_mem_unitBall, fun _ _ _ => le_rfl⟩⟩

lemma expectedObliviousRegret_zero (π : Policy d T) :
    expectedObliviousRegret π (fun _ _ => (0 : ℝ)) = 0 := by
  let _ := π.measSeed
  let _ := π.isProb
  unfold expectedObliviousRegret staticRegret
  have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
  simp

/-- The constant-zero stochastic loss law is restricted. -/
noncomputable def zeroLossLaw (d : ℕ) : LossLaw d where
  Sample := Unit
  measSample := inferInstance
  law := Measure.dirac ()
  isProb := inferInstance
  loss := fun _ _ => 0
  loss_measurable := measurable_const
  loss_convex := fun _ => convexOn_const 0 convex_unitBall
  loss_range := fun _ _ _ => by norm_num

lemma isRestrictedLossLaw_zero : IsRestrictedLossLaw (zeroLossLaw d) := by
  refine ⟨Filter.Eventually.of_forall fun _ x _ y _ => by
      simp only [zeroLossLaw, sub_self, abs_zero]; positivity,
    ⟨0, zero_mem_unitBall, Filter.Eventually.of_forall fun _ _ _ => le_rfl⟩⟩

lemma expectedStochasticRegret_zero (π : Policy d T) :
    expectedStochasticRegret π (zeroLossLaw d) = 0 := by
  let _ := π.measSeed
  let _ := π.isProb
  unfold expectedStochasticRegret staticRegret zeroLossLaw
  have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
  simp

lemma adversarialMinimaxRestricted_le_adversarialMinimax (d T : ℕ) :
    adversarialMinimaxRestricted d T ≤ adversarialMinimax d T := by
  unfold adversarialMinimaxRestricted adversarialMinimax
  apply ciInf_mono
  · refine ⟨-(T : ℝ), ?_⟩
    rintro _ ⟨π, rfl⟩
    have hbdd : BddAbove (Set.range fun f : { f // IsRestrictedObliviousSeq f } =>
        expectedObliviousRegret π f.1) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨f, rfl⟩
      exact (expectedObliviousRegret_bounds π f.2.1).2
    exact le_trans (by linarith [expectedObliviousRegret_zero π] : -(T : ℝ) ≤
        expectedObliviousRegret π (fun _ _ => 0))
      (le_ciSup hbdd ⟨fun _ _ => 0, isRestrictedObliviousSeq_zero⟩)
  · intro π
    have : Nonempty { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsRestrictedObliviousSeq f } :=
      ⟨⟨fun _ _ => 0, isRestrictedObliviousSeq_zero⟩⟩
    apply ciSup_le
    intro f
    have hbdd : BddAbove (Set.range fun g : { g // IsObliviousSeq g } =>
        expectedObliviousRegret π g.1) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨g, rfl⟩
      exact (expectedObliviousRegret_bounds π g.2).2
    exact le_ciSup hbdd ⟨f.1, f.2.1⟩

lemma stochasticMinimaxRestricted_le_stochasticMinimax (d T : ℕ) :
    stochasticMinimaxRestricted d T ≤ stochasticMinimax d T := by
  unfold stochasticMinimaxRestricted stochasticMinimax
  apply ciInf_mono
  · refine ⟨-(T : ℝ), ?_⟩
    rintro _ ⟨π, rfl⟩
    have hbdd : BddAbove (Set.range fun D : { D : LossLaw d // IsRestrictedLossLaw D } =>
        expectedStochasticRegret π D.1) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨D, rfl⟩
      exact (expectedStochasticRegret_bounds π D.1).2
    exact le_trans (by linarith [expectedStochasticRegret_zero π] : -(T : ℝ) ≤
        expectedStochasticRegret π (zeroLossLaw d))
      (le_ciSup hbdd ⟨zeroLossLaw d, isRestrictedLossLaw_zero⟩)
  · intro π
    have : Nonempty { D : LossLaw d // IsRestrictedLossLaw D } :=
      ⟨⟨zeroLossLaw d, isRestrictedLossLaw_zero⟩⟩
    apply ciSup_le
    intro D
    have hbdd : BddAbove (Set.range fun E : LossLaw d => expectedStochasticRegret π E) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨E, rfl⟩
      exact (expectedStochasticRegret_bounds π E).2
    exact le_ciSup hbdd D.1

lemma adversarialMinimax_le_of_policy (π : Policy d T) {B : ℝ}
    (hB : ∀ f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ,
      IsObliviousSeq f → expectedObliviousRegret π f ≤ B) :
    adversarialMinimax d T ≤ B := by
  unfold adversarialMinimax
  have hbdd_inf : BddBelow (Set.range fun π' : Policy d T =>
      ⨆ f : { f // IsObliviousSeq f }, expectedObliviousRegret π' f.1) := by
    refine ⟨-(T : ℝ), ?_⟩
    rintro _ ⟨π', rfl⟩
    have hbdd : BddAbove (Set.range fun f : { f // IsObliviousSeq f } =>
        expectedObliviousRegret π' f.1) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨f, rfl⟩
      exact (expectedObliviousRegret_bounds π' f.2).2
    exact le_trans (by linarith [expectedObliviousRegret_zero π'] : -(T : ℝ) ≤
        expectedObliviousRegret π' (fun _ _ => 0))
      (le_ciSup hbdd ⟨fun _ _ => 0, isRestrictedObliviousSeq_zero.1⟩)
  refine le_trans (ciInf_le hbdd_inf π) ?_
  have : Nonempty { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f } :=
    ⟨⟨fun _ _ => 0, isRestrictedObliviousSeq_zero.1⟩⟩
  exact ciSup_le fun f => hB f.1 f.2

lemma adversarialMinimax_le_T (d T : ℕ) : adversarialMinimax d T ≤ (T : ℝ) :=
  adversarialMinimax_le_of_policy (constZeroPolicy d T)
    (fun _ hf => (expectedObliviousRegret_bounds (constZeroPolicy d T) hf).2)

lemma stochasticMinimax_le_of_policy (π : Policy d T) {B : ℝ}
    (hB : ∀ D : LossLaw d, expectedStochasticRegret π D ≤ B) :
    stochasticMinimax d T ≤ B := by
  unfold stochasticMinimax
  have hbdd_inf : BddBelow (Set.range fun π' : Policy d T =>
      ⨆ D : LossLaw d, expectedStochasticRegret π' D) := by
    refine ⟨-(T : ℝ), ?_⟩
    rintro _ ⟨π', rfl⟩
    have hbdd : BddAbove (Set.range fun D : LossLaw d => expectedStochasticRegret π' D) := by
      refine ⟨(T : ℝ), ?_⟩
      rintro _ ⟨D, rfl⟩
      exact (expectedStochasticRegret_bounds π' D).2
    exact le_trans (by linarith [expectedStochasticRegret_zero π'] : -(T : ℝ) ≤
        expectedStochasticRegret π' (zeroLossLaw d))
      (le_ciSup hbdd (zeroLossLaw d))
  refine le_trans (ciInf_le hbdd_inf π) ?_
  have : Nonempty (LossLaw d) := ⟨zeroLossLaw d⟩
  exact ciSup_le hB

lemma stochasticMinimax_le_T (d T : ℕ) : stochasticMinimax d T ≤ (T : ℝ) :=
  stochasticMinimax_le_of_policy (constZeroPolicy d T)
    (fun D => (expectedStochasticRegret_bounds (constZeroPolicy d T) D).2)

/-- Bayes-to-minimax lower bound: any single probability law over restricted oblivious sequences
that forces Bayes expected regret `≥ B` against every policy implies
`B ≤ adversarialMinimaxRestricted d T ≤ adversarialMinimax d T`. -/
lemma bayes_lower_bound_le_adversarialMinimaxRestricted
    {Θ : Type*} [MeasurableSpace Θ] (μ : Measure Θ) [IsProbabilityMeasure μ]
    (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hF_res : ∀ θ, IsRestrictedObliviousSeq (F θ))
    (hF_meas : ∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2))
    {B : ℝ}
    (hBayes : ∀ π : Policy d T, B ≤ ∫ θ, expectedObliviousRegret π (F θ) ∂μ) :
    B ≤ adversarialMinimaxRestricted d T := by
  unfold adversarialMinimaxRestricted
  have : Nonempty (Policy d T) := ⟨constZeroPolicy d T⟩
  apply le_ciInf
  intro π
  set S : ℝ := ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsRestrictedObliviousSeq f },
    expectedObliviousRegret π f.1
  have hbdd : BddAbove (Set.range fun f : { f // IsRestrictedObliviousSeq f } =>
      expectedObliviousRegret π f.1) := by
    refine ⟨(T : ℝ), ?_⟩
    rintro _ ⟨f, rfl⟩
    exact (expectedObliviousRegret_bounds π f.2.1).2
  have hle : ∀ θ, expectedObliviousRegret π (F θ) ≤ S :=
    fun θ => le_ciSup hbdd ⟨F θ, hF_res θ⟩
  have hint : Integrable (fun θ => expectedObliviousRegret π (F θ)) μ := by
    let _ := π.measSeed
    let _ := π.isProb
    have hmeas_joint : Measurable (fun p : π.Seed × Θ =>
        staticRegret (F p.2) (playAction π (F p.2) p.1)) := by
      unfold staticRegret
      apply Measurable.sub
      · apply Finset.measurable_sum
        intro t _
        exact (hF_meas t).comp (measurable_snd.prodMk
          (measurable_playAction_joint π F hF_meas t))
      · have hinf : Measurable (fun θ : Θ => ⨅ x : UnitBall d, ∑ t : Fin T, F θ t x.1) :=
          measurable_iInf_sum_loss F hF_meas
            (fun θ t => (hF_res θ).1 t |>.2.1)
            (fun θ t => (hF_res θ).1 t |>.2.2)
        exact hinf.comp measurable_snd
    have hint_joint : Integrable (fun p : π.Seed × Θ =>
        staticRegret (F p.2) (playAction π (F p.2) p.1)) (π.seedLaw.prod μ) := by
      refine Integrable.of_bound hmeas_joint.aestronglyMeasurable (T : ℝ) ?_
      filter_upwards with p
      rw [Real.norm_eq_abs, abs_le]
      exact staticRegret_bounds (fun t => (hF_res p.2).1 t |>.2.2) (playAction_mem π (F p.2) p.1)
    exact hint_joint.integral_prod_right
  calc B ≤ ∫ θ, expectedObliviousRegret π (F θ) ∂μ := hBayes π
    _ ≤ ∫ _ : Θ, S ∂μ := integral_mono hint (integrable_const S) hle
    _ = S := by simp

end RegretAndMinimax

end ML2BCO
