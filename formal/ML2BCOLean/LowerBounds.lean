module

public import ML2BCOLean.WeightedBlocks
public import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Adversarial Oblivious Lower Bounds (Theorems 1 and 2)

This module proves Section 3.5 of `main.tex`:
- **Theorem 1 (`thm_main_law`, `thm_main`)**: For every `0 < η ≤ 1`, integer `d ≥ max 4096 (256 / η)`,
  and integer `T ≥ ⌈d^{4+η}⌉`, a single probability law on restricted (`1/8`-Lipschitz, `[0,1]`-valued,
  convex, common-minimizer) oblivious sequences forces expected static regret at least
  `(10^-4 / 192) √η d^{3/2} √T` against every policy; hence the same lower bound holds for both
  `adversarialMinimaxRestricted d T` and `adversarialMinimax d T`.
- **Theorem 2 (`thm_all`, `thm_transition`, `thm_fourth`)**: For all `d ≥ 4096, T ≥ 1`,
  Eq. (3) (`A_d(T) ≥ (10^-4 / (12 √128)) min {T, √d T^{3/4}, d^{3/2} √T / √log(2d)}`),
  Eq. (4) (`z ≥ 1 ⇒ A_d(T) ≥ (10^-4 / 12) d √(T min {d/256, M (1 + log z) / 8})`), and
  Eq. (5) (`A_d(d^4) ≥ c d^{7/2} √(log log d / log d)` for an absolute `c > 0`),
  all holding even under the `1/8`-Lipschitz common-minimizer restriction.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped BigOperators ENNReal NNReal

namespace ML2BCO

section LogHelpers

lemma log_two_le_three_fourths : Real.log 2 ≤ 3 / 4 := by
  have hexp : (2 : ℝ) ≤ Real.exp (3 / 4) := by
    have hsum := Real.sum_le_exp_of_nonneg (x := (3 / 4 : ℝ)) (by norm_num) 3
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at hsum
    norm_num at hsum
    linarith
  exact (Real.log_le_iff_le_exp (by norm_num)).mpr hexp

lemma one_le_log_d {d : ℕ} (hd : 4096 ≤ d) : 1 ≤ Real.log (d : ℝ) := by
  have he : Real.exp 1 < 4096 := lt_trans Real.exp_one_lt_d9 (by norm_num)
  have hd' : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have h1 : Real.exp 1 ≤ (d : ℝ) := le_trans he.le hd'
  calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
    _ ≤ Real.log (d : ℝ) := Real.log_le_log (Real.exp_pos 1) h1

lemma one_le_log_two_mul {d : ℕ} (hd : 4096 ≤ d) : 1 ≤ Real.log (2 * (d : ℝ)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  exact le_trans (one_le_log_d hd) (Real.log_le_log hd_pos (by linarith))

lemma log_two_mul_le_div_256 {d : ℕ} (hd : 4096 ≤ d) :
    Real.log (2 * (d : ℝ)) ≤ (d : ℝ) / 256 := by
  have hd_ge : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := by linarith
  have hfac : 2 * (d : ℝ) = (2 : ℝ) ^ 13 * ((d : ℝ) / 4096) := by ring
  rw [hfac, Real.log_mul (by positivity) (by positivity), Real.log_pow]
  have h1 : (13 : ℝ) * Real.log 2 ≤ 39 / 4 := by linarith [log_two_le_three_fourths]
  have h2 : Real.log ((d : ℝ) / 4096) ≤ (d : ℝ) / 4096 - 1 :=
    Real.log_le_sub_one_of_pos (by positivity)
  push_cast
  linarith

lemma log_one_sub_ge_neg_two_mul {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1 / 2) :
    -2 * q ≤ Real.log (1 - q) := by
  have h1mq : 0 < 1 - q := by linarith
  have hlog := Real.log_le_sub_one_of_pos (inv_pos.mpr h1mq)
  rw [Real.log_inv] at hlog
  have hdiv : (1 - q)⁻¹ - 1 ≤ 2 * q := by
    have hinv : (1 - q)⁻¹ - 1 = q / (1 - q) := by field_simp [h1mq.ne']; ring
    rw [hinv, div_le_iff₀ h1mq]
    nlinarith
  linarith

lemma one_le_nat_floor {x : ℝ} (hx : 1 ≤ x) : 1 ≤ Nat.floor x :=
  Nat.le_floor (by simpa using hx)

lemma eq_of_sq_eq_of_nonneg {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (h : x ^ 2 = y ^ 2) : x = y := by
  nlinarith

lemma le_of_sq_le_of_nonneg {x y : ℝ} (hy : 0 ≤ y) (h : x ^ 2 ≤ y ^ 2) : x ≤ y := by
  nlinarith

lemma min_div_two (x y : ℝ) : min x y / 2 = min (x / 2) (y / 2) := by
  rw [div_eq_mul_inv, min_mul_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ (2 : ℝ)⁻¹)]
  simp [div_eq_mul_inv]

lemma half_le_nat_floor {x : ℝ} (hx : 1 ≤ x) : x / 2 ≤ (Nat.floor x : ℝ) := by
  by_cases hx2 : x < 2
  · have h1 : (1 : ℝ) ≤ (Nat.floor x : ℝ) := by
      exact_mod_cast one_le_nat_floor hx
    linarith
  · push Not at hx2
    have hlt := Nat.lt_floor_add_one x
    linarith

lemma geom_weights_props {d m : ℕ} (hm1 : 1 ≤ m) (hmd2 : 2 * m ≤ d) (hd : 4096 ≤ d) :
    let q : ℝ := 64 * Real.log (2 * (d : ℝ)) / (d : ℝ)
    let α : Fin m → ℝ := fun i => Real.sqrt (q * (1 - q) ^ i.1)
    let a : ℝ := Real.sqrt (q * (1 - q) ^ (m - 1))
    (0 < q ∧ q ≤ 1 / 4) ∧
    (∀ i : Fin m, a ≤ α i) ∧
    (∑ i : Fin m, α i ^ 2 ≤ 1) ∧
    (∀ i : Fin m, blockDelta d m α i ≤ ((2 * (d : ℝ)) ^ 16)⁻¹) ∧
    (q * Real.exp (-2 * q * (m : ℝ)) ≤ a ^ 2) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hlog_ge : 1 ≤ Real.log (2 * (d : ℝ)) := one_le_log_two_mul hd
  have hlog_le : Real.log (2 * (d : ℝ)) ≤ (d : ℝ) / 256 := log_two_mul_le_div_256 hd
  let q : ℝ := 64 * Real.log (2 * (d : ℝ)) / (d : ℝ)
  have hq0 : 0 < q := by dsimp [q]; positivity
  have hq14 : q ≤ 1 / 4 := by
    dsimp [q]
    rw [div_le_iff₀ hd_pos]
    linarith
  have h1mq_pos : 0 < 1 - q := by linarith
  have h1mq_le1 : 1 - q ≤ 1 := by linarith
  let α : Fin m → ℝ := fun i => Real.sqrt (q * (1 - q) ^ i.1)
  let a : ℝ := Real.sqrt (q * (1 - q) ^ (m - 1))
  have hα_sq : ∀ i : Fin m, α i ^ 2 = q * (1 - q) ^ i.1 := fun i =>
    Real.sq_sqrt (mul_nonneg hq0.le (pow_nonneg h1mq_pos.le _))
  have ha_sq : a ^ 2 = q * (1 - q) ^ (m - 1) :=
    Real.sq_sqrt (mul_nonneg hq0.le (pow_nonneg h1mq_pos.le _))
  refine ⟨⟨hq0, hq14⟩, ?_, ?_, ?_, ?_⟩
  · intro i
    apply Real.sqrt_le_sqrt
    refine mul_le_mul_of_nonneg_left ?_ hq0.le
    exact pow_le_pow_of_le_one h1mq_pos.le h1mq_le1 (by omega : i.1 ≤ m - 1)
  · have hsum_eq : ∑ i : Fin m, α i ^ 2 = 1 - (1 - q) ^ m := by
      simp_rw [hα_sq]
      rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun k => (1 - q) ^ k)]
      have hne : (1 - q) ≠ 1 := by linarith
      rw [geom_sum_eq hne]
      field_simp [hq0.ne']
      ring
    rw [hsum_eq]
    have : 0 ≤ (1 - q) ^ m := pow_nonneg h1mq_pos.le m
    linarith
  · intro i
    unfold blockDelta
    split_ifs with hR
    · have htail_le : tailSq α i ≤ α i ^ 2 / q := by
        have htail_eq : tailSq α i = (1 - q) ^ (i.1 + 1) - (1 - q) ^ m := by
          unfold tailSq
          have hsplit : ∑ j : Fin m, (if i.1 < j.1 then α j ^ 2 else 0) =
              (∑ j : Fin m, α j ^ 2) - ∑ j : Fin m, (if j.1 < i.1 + 1 then α j ^ 2 else 0) := by
            have hadd : (∑ j : Fin m, (if i.1 < j.1 then α j ^ 2 else 0)) +
                (∑ j : Fin m, (if j.1 < i.1 + 1 then α j ^ 2 else 0)) = ∑ j : Fin m, α j ^ 2 := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun j _ => ?_
              by_cases hj : i.1 < j.1
              · have hnot : ¬(j.1 < i.1 + 1) := by omega
                simp [hj, hnot]
              · have hlt : j.1 < i.1 + 1 := by omega
                simp [hj, hlt]
            linarith
          have htot : ∑ j : Fin m, α j ^ 2 = 1 - (1 - q) ^ m := by
            simp_rw [hα_sq]
            rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun k => (1 - q) ^ k),
              geom_sum_eq (by linarith : (1 - q) ≠ 1)]
            field_simp [hq0.ne']; ring
          have hpref : ∑ j : Fin m, (if j.1 < i.1 + 1 then α j ^ 2 else 0) = 1 - (1 - q) ^ (i.1 + 1) := by
            simp_rw [hα_sq]
            have hrange : ∑ j : Fin m, (if j.1 < i.1 + 1 then q * (1 - q) ^ j.1 else 0) =
                ∑ k ∈ Finset.range (i.1 + 1), q * (1 - q) ^ k := by
              rw [Fin.sum_univ_eq_sum_range (fun k => if k < i.1 + 1 then q * (1 - q) ^ k else 0)]
              symm
              rw [← Finset.sum_subset (Finset.range_mono (by omega : i.1 + 1 ≤ m))]
              · refine Finset.sum_congr rfl fun k hk => ?_
                have hlt : k < i.1 + 1 := Finset.mem_range.mp hk
                simp [hlt]
              · intro k _ hk
                have hnlt : ¬(k < i.1 + 1) := by simpa [Finset.mem_range] using hk
                simp [hnlt]
            rw [hrange, ← Finset.mul_sum, geom_sum_eq (by linarith : (1 - q) ≠ 1)]
            field_simp [hq0.ne']; ring
          rw [hsplit, htot, hpref]; ring
        rw [htail_eq, hα_sq]
        have h1 : (1 - q) ^ (i.1 + 1) - (1 - q) ^ m ≤ (1 - q) ^ (i.1 + 1) := by
          linarith [pow_nonneg h1mq_pos.le m]
        have h2 : (1 - q) ^ (i.1 + 1) ≤ (1 - q) ^ i.1 := by
          rw [pow_succ]; nlinarith [pow_nonneg h1mq_pos.le i.1]
        have h3 : q * (1 - q) ^ i.1 / q = (1 - q) ^ i.1 := by field_simp [hq0.ne']
        linarith
      have hpstar_ge : (d : ℝ) / 2 ≤ ((d - m + 1 : ℕ) : ℝ) := by
        have hnat : d ≤ 2 * (d - m + 1) := by omega
        have hr : (d : ℝ) ≤ 2 * ((d - m + 1 : ℕ) : ℝ) := by exact_mod_cast hnat
        linarith
      have hα_sq_pos : 0 < α i ^ 2 := by rw [hα_sq]; positivity
      have hexp_arg : 16 * Real.log (2 * (d : ℝ)) ≤
          ((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i) := by
        have h1 : q ≤ α i ^ 2 / tailSq α i := by
          rw [le_div_iff₀ hR]
          have := (le_div_iff₀ hq0).mp htail_le
          linarith
        have h2 : ((d : ℝ) / 2) * q ≤ ((d - m + 1 : ℕ) : ℝ) * (α i ^ 2 / tailSq α i) :=
          mul_le_mul hpstar_ge h1 hq0.le (by positivity)
        have h3 : ((d : ℝ) / 2) * q / 2 = 16 * Real.log (2 * (d : ℝ)) := by
          dsimp [q]; field_simp [hd_pos.ne']; ring
        have h4 : ((d - m + 1 : ℕ) : ℝ) * (α i ^ 2 / tailSq α i) / 2 =
            ((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i) := by ring
        linarith
      calc Real.exp (-((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i))
          = Real.exp (-(((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i))) := by congr 1; ring
        _ ≤ Real.exp (-(16 * Real.log (2 * (d : ℝ)))) := Real.exp_le_exp.mpr (by linarith)
        _ = ((2 * (d : ℝ)) ^ 16)⁻¹ := by
            rw [Real.exp_neg, show (16 : ℝ) * Real.log (2 * (d : ℝ)) = ((16 : ℕ) : ℝ) * Real.log (2 * (d : ℝ)) by norm_num, ← Real.log_pow, Real.exp_log (by positivity)]
    · positivity
  · rw [ha_sq]
    have hpow_ge : (1 - q) ^ m ≤ (1 - q) ^ (m - 1) :=
      pow_le_pow_of_le_one h1mq_pos.le h1mq_le1 (Nat.sub_le m 1)
    have hexp_le : Real.exp (-2 * q * (m : ℝ)) ≤ (1 - q) ^ m := by
      have hlog := log_one_sub_ge_neg_two_mul hq0.le (by linarith : q ≤ 1 / 2)
      have hmul : -2 * q * (m : ℝ) ≤ (m : ℝ) * Real.log (1 - q) := by
        have := mul_le_mul_of_nonneg_left hlog (Nat.cast_nonneg m)
        linarith
      calc Real.exp (-2 * q * (m : ℝ))
          ≤ Real.exp ((m : ℝ) * Real.log (1 - q)) := Real.exp_le_exp.mpr hmul
        _ = (1 - q) ^ m := by
            rw [← Real.log_pow, Real.exp_log (pow_pos h1mq_pos m)]
    exact mul_le_mul_of_nonneg_left (le_trans hexp_le hpow_ge) hq0.le

end LogHelpers

section HeadlineLowerBounds

/-- Theorem 1 (Large horizons, single-law Bayes form, Eq. (2)):
For every `0 < η ≤ 1`, `d ≥ max 4096 (256 / η)`, and `T ≥ ⌈d^{4+η}⌉`, there exists one fixed
probability law on restricted (`1/8`-Lipschitz, `[0,1]`-valued, convex, common-minimizer)
oblivious sequences forcing expected static regret at least
`(10^-4 / 192) √η d^{3/2} √T` against every policy. -/
theorem thm_main_law {η : ℝ} (hη0 : 0 < η) (hη1 : η ≤ 1)
    {d T : ℕ} (hd : 4096 ≤ d) (hdη : 256 / η ≤ (d : ℝ))
    (hT : Nat.ceil ((d : ℝ) ^ (4 + η)) ≤ T) :
    ∃ (Θ : Type) (_ : MeasurableSpace Θ) (ν : Measure Θ) (_ : IsProbabilityMeasure ν)
      (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ),
      (∀ θ, IsRestrictedObliviousSeq (F θ)) ∧
      (∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) ∧
      (∀ π : Policy d T,
        ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
          ∫ θ, expectedObliviousRegret π (F θ) ∂ν) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by
    have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    linarith
  have hηd : 256 ≤ η * (d : ℝ) := by
    have := (div_le_iff₀ hη0).mp hdη
    linarith
  let m : ℕ := Nat.floor (η * (d : ℝ) / 128)
  have hm_ge_real : η * (d : ℝ) / 256 ≤ (m : ℝ) := by
    have h1 := half_le_nat_floor (x := η * (d : ℝ) / 128) (by linarith)
    dsimp [m]; linarith
  have hm_le_real : (m : ℝ) ≤ η * (d : ℝ) / 128 := Nat.floor_le (by positivity)
  have hm1 : 1 ≤ m := one_le_nat_floor (by linarith)
  have hmd2 : 2 * m ≤ d := by
    have hr : (2 * m : ℝ) ≤ (d : ℝ) := by
      have : (m : ℝ) ≤ (d : ℝ) / 128 := by nlinarith
      linarith
    exact_mod_cast hr
  have hT_rpow : (d : ℝ) ^ (4 + η) ≤ (T : ℝ) := by
    have h1 : ((Nat.ceil ((d : ℝ) ^ (4 + η)) : ℕ) : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
    exact le_trans (Nat.le_ceil _) h1
  have hd4_le_T : (d : ℝ) ^ 4 ≤ (T : ℝ) := by
    have h4 : (d : ℝ) ^ (4 : ℝ) ≤ (d : ℝ) ^ (4 + η) :=
      Real.rpow_le_rpow_of_exponent_le hd_ge1 (by linarith)
    rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast] at h4
    exact le_trans h4 hT_rpow
  have hmT : m ≤ T := by
    have hmr : (m : ℝ) ≤ (T : ℝ) := by
      have hd_le_d4 : (d : ℝ) ≤ (d : ℝ) ^ 4 := by
        have : (1 : ℝ) ≤ (d : ℝ) ^ 3 := one_le_pow₀ hd_ge1
        nlinarith
      have hmd_r : (m : ℝ) ≤ (d : ℝ) := by exact_mod_cast (by omega : m ≤ d)
      linarith
    exact_mod_cast hmr
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  -- Apply geometric weights.
  let q : ℝ := 64 * Real.log (2 * (d : ℝ)) / (d : ℝ)
  let α : Fin m → ℝ := fun i => Real.sqrt (q * (1 - q) ^ i.1)
  let a : ℝ := Real.sqrt (q * (1 - q) ^ (m - 1))
  have ⟨⟨hq0, hq14⟩, ha_le, hα_sum, hδ_le, ha_sq_lb⟩ := geom_weights_props hm1 hmd2 hd
  -- Show `d ^ (-1 - η) ≤ a ^ 2` (Eq. (30)).
  have ha_sq_rpow : (d : ℝ) ^ (-(1 + η)) ≤ a ^ 2 := by
    have h2qm : 2 * q * (m : ℝ) ≤ η * Real.log (2 * (d : ℝ)) := by
      calc 2 * q * (m : ℝ) ≤ 2 * q * (η * (d : ℝ) / 128) := by gcongr
        _ = η * Real.log (2 * (d : ℝ)) := by dsimp [q]; field_simp [hd_pos.ne']; ring
    have hexp_ge : (2 * (d : ℝ)) ^ (-η) ≤ Real.exp (-2 * q * (m : ℝ)) := by
      have h1 : -(η * Real.log (2 * (d : ℝ))) ≤ -2 * q * (m : ℝ) := by linarith
      calc (2 * (d : ℝ)) ^ (-η)
          = Real.exp (Real.log (2 * (d : ℝ)) * (-η)) := Real.rpow_def_of_pos (by positivity) (-η)
        _ = Real.exp (-(η * Real.log (2 * (d : ℝ)))) := by congr 1; ring
        _ ≤ Real.exp (-2 * q * (m : ℝ)) := Real.exp_le_exp.mpr h1
    have hq_ge : (2 : ℝ) ^ η / (d : ℝ) ≤ q := by
      have h2η : (2 : ℝ) ^ η ≤ 2 := by
        calc (2 : ℝ) ^ η ≤ (2 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) hη1
          _ = 2 := Real.rpow_one 2
      have h64 : (2 : ℝ) ≤ 64 * Real.log (2 * (d : ℝ)) := by linarith [one_le_log_two_mul hd]
      dsimp [q]
      exact div_le_div_of_nonneg_right (le_trans h2η h64) hd_pos.le
    have hprod : ((2 : ℝ) ^ η / (d : ℝ)) * (2 * (d : ℝ)) ^ (-η) = (d : ℝ) ^ (-(1 + η)) := by
      rw [Real.mul_rpow (by norm_num) hd_pos.le]
      have h2c : (2 : ℝ) ^ η * (2 : ℝ) ^ (-η) = 1 := by
        rw [← Real.rpow_add (by norm_num), add_neg_cancel, Real.rpow_zero]
      have hd_eq : (d : ℝ) ^ (-(1 + η)) = (d : ℝ)⁻¹ * (d : ℝ) ^ (-η) := by
        rw [show -(1 + η) = (-1 : ℝ) + (-η) by ring, Real.rpow_add hd_pos, Real.rpow_neg_one]
      rw [hd_eq, div_eq_mul_inv]
      calc (2 : ℝ) ^ η * (d : ℝ)⁻¹ * ((2 : ℝ) ^ (-η) * (d : ℝ) ^ (-η))
          = ((2 : ℝ) ^ η * (2 : ℝ) ^ (-η)) * ((d : ℝ)⁻¹ * (d : ℝ) ^ (-η)) := by ring
        _ = (d : ℝ)⁻¹ * (d : ℝ) ^ (-η) := by rw [h2c, one_mul]
    calc (d : ℝ) ^ (-(1 + η))
        = ((2 : ℝ) ^ η / (d : ℝ)) * (2 * (d : ℝ)) ^ (-η) := hprod.symm
      _ ≤ q * Real.exp (-2 * q * (m : ℝ)) := mul_le_mul hq_ge hexp_ge (by positivity) hq0.le
      _ ≤ a ^ 2 := ha_sq_lb
  have ha_ge : (d : ℝ)⁻¹ ≤ a := by
    have ha_nn : 0 ≤ a := Real.sqrt_nonneg _
    have hsq : ((d : ℝ)⁻¹) ^ 2 ≤ a ^ 2 := by
      have h1 : ((d : ℝ)⁻¹) ^ 2 = (d : ℝ) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hd_pos.le, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, inv_pow]
      have h2 : (d : ℝ) ^ (-2 : ℝ) ≤ (d : ℝ) ^ (-(1 + η)) :=
        Real.rpow_le_rpow_of_exponent_le hd_ge1 (by linarith)
      linarith
    nlinarith [inv_nonneg.mpr hd_pos.le]
  -- Horizon check: `d * √(m * T) ≤ a * T`.
  have hmin_eq : (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) ≤ a * (T : ℝ) := by
    have hsq : ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) ^ 2 ≤ (a * (T : ℝ)) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
      have hm_le_d : (m : ℝ) ≤ (d : ℝ) := by exact_mod_cast (by omega : m ≤ d)
      have hratio : (d : ℝ) ^ 2 * (m : ℝ) ≤ (d : ℝ) ^ (-(1 + η)) * (T : ℝ) := by
        have h1 : (d : ℝ) ^ 2 * (m : ℝ) ≤ (d : ℝ) ^ 3 := by nlinarith [sq_nonneg (d : ℝ)]
        have h2 : (d : ℝ) ^ 3 = (d : ℝ) ^ (-(1 + η)) * (d : ℝ) ^ (4 + η) := by
          rw [← Real.rpow_add hd_pos, show -(1 + η) + (4 + η) = ((3 : ℕ) : ℝ) by ring, Real.rpow_natCast]
        have h3 : (d : ℝ) ^ (-(1 + η)) * (d : ℝ) ^ (4 + η) ≤ (d : ℝ) ^ (-(1 + η)) * (T : ℝ) :=
          mul_le_mul_of_nonneg_left hT_rpow (by positivity)
        linarith
      have h4 : (d : ℝ) ^ (-(1 + η)) * (T : ℝ) ≤ a ^ 2 * (T : ℝ) :=
        mul_le_mul_of_nonneg_right ha_sq_rpow hT_pos.le
      nlinarith [hT_pos]
    have ha_nn : 0 ≤ a := Real.sqrt_nonneg (q * (1 - q) ^ (m - 1))
    exact le_of_sq_le_of_nonneg (mul_nonneg ha_nn hT_pos.le) hsq
  -- Apply Proposition 6 (`prop_weighted_blocks_law`).
  have hprop := prop_weighted_blocks_law hm1 hmT hmd2 hd ha_ge ha_le hα_sum hδ_le le_rfl
  refine ⟨SignRows d m × (Fin T → ℝ), inferInstance, (unifSignMeasure d m).prod (unifCube T),
    inferInstance, _, hprop.1, hprop.2.1, fun π => ?_⟩
  have hpi := hprop.2.2 π
  rw [min_eq_right hmin_eq] at hpi
  have hlb : ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
      ((1 / 10000 : ℝ) / 12) * ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) := by
    have hd32 : (d : ℝ) ^ ((3 : ℝ) / 2) = (d : ℝ) * Real.sqrt (d : ℝ) := by
      rw [Real.sqrt_eq_rpow, show (3 : ℝ) / 2 = 1 + 1 / 2 by norm_num,
        Real.rpow_add hd_pos, Real.rpow_one]
    have hsqrt_m : Real.sqrt η * Real.sqrt (d : ℝ) / 16 ≤ Real.sqrt (m : ℝ) := by
      have h1 : (Real.sqrt η * Real.sqrt (d : ℝ) / 16) ^ 2 = η * (d : ℝ) / 256 := by
        rw [div_pow, mul_pow, Real.sq_sqrt hη0.le, Real.sq_sqrt hd_pos.le]; norm_num
      have h2 : (Real.sqrt (m : ℝ)) ^ 2 = (m : ℝ) := Real.sq_sqrt (Nat.cast_nonneg m)
      nlinarith [Real.sqrt_nonneg η, Real.sqrt_nonneg (d : ℝ), Real.sqrt_nonneg (m : ℝ)]
    have hsqrt_mT : Real.sqrt ((m : ℝ) * (T : ℝ)) = Real.sqrt (m : ℝ) * Real.sqrt (T : ℝ) :=
      Real.sqrt_mul (Nat.cast_nonneg m) (T : ℝ)
    rw [hd32, hsqrt_mT]
    have hmul := mul_le_mul_of_nonneg_right hsqrt_m (Real.sqrt_nonneg (T : ℝ))
    have hmul2 := mul_le_mul_of_nonneg_left hmul (mul_nonneg (by norm_num : (0 : ℝ) ≤ (1 / 10000 : ℝ) / 12) hd_pos.le)
    linarith
  exact le_trans hlb hpi

/-- Theorem 1 (Large horizons, minimax form, Eq. (2)):
Both `adversarialMinimaxRestricted d T` and `adversarialMinimax d T` are at least
`(10^-4 / 192) √η d^{3/2} √T`. -/
theorem thm_main {η : ℝ} (hη0 : 0 < η) (hη1 : η ≤ 1)
    {d T : ℕ} (hd : 4096 ≤ d) (hdη : 256 / η ≤ (d : ℝ))
    (hT : Nat.ceil ((d : ℝ) ^ (4 + η)) ≤ T) :
    ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
      adversarialMinimaxRestricted d T ∧
    ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
      adversarialMinimax d T := by
  obtain ⟨Θ, mΘ, ν, hν, F, hres, hmeas, hbayes⟩ := thm_main_law hη0 hη1 hd hdη hT
  have h1 := bayes_lower_bound_le_adversarialMinimaxRestricted ν F hres hmeas hbayes
  exact ⟨h1, le_trans h1 (adversarialMinimaxRestricted_le_adversarialMinimax d T)⟩

/-- Theorem 2, Part 1 (All horizons, Eq. (3)):
For all `d ≥ 4096, T ≥ 1`, even on `1/8`-Lipschitz losses sharing a minimizer,
`A_d(T) ≥ (10^-4 / (12 √128)) min {T, √d T^{3/4}, d^{3/2} √T / √(log (2d))}`. -/
theorem thm_all {d T : ℕ} (hd : 4096 ≤ d) (hT : 1 ≤ T) :
    let rhs := ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) *
      min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))))
    rhs ≤ adversarialMinimaxRestricted d T ∧ rhs ≤ adversarialMinimax d T := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have hlog_ge : 1 ≤ Real.log (2 * (d : ℝ)) := one_le_log_two_mul hd
  have hlog_le : Real.log (2 * (d : ℝ)) ≤ (d : ℝ) / 256 := log_two_mul_le_div_256 hd
  let M : ℝ := (d : ℝ) / (64 * Real.log (2 * (d : ℝ)))
  have hM_ge4 : 4 ≤ M := by
    dsimp [M]; rw [le_div_iff₀ (by positivity)]; linarith
  have hM_le_half : M ≤ (d : ℝ) / 2 := by
    dsimp [M]; rw [div_le_iff₀ (by positivity)]
    have : 2 ≤ 64 * Real.log (2 * (d : ℝ)) := by linarith
    nlinarith
  let b : ℝ := Real.sqrt (T : ℝ) / (d : ℝ)
  let m : ℕ := min (Nat.floor M) (max 1 (Nat.floor b))
  have hm1 : 1 ≤ m := by
    have h1 : 1 ≤ Nat.floor M := one_le_nat_floor (by linarith)
    exact le_min h1 (le_max_left 1 _)
  have hmd2 : 2 * m ≤ d := by
    have hm_le_M : (m : ℝ) ≤ M := le_trans (by exact_mod_cast min_le_left _ _) (Nat.floor_le (by linarith))
    have : (2 * m : ℝ) ≤ (d : ℝ) := by linarith
    exact_mod_cast this
  have hmT : m ≤ T := by
    by_cases hb1 : b < 1
    · have hfl0 : Nat.floor b = 0 := Nat.floor_eq_zero.mpr hb1
      have : m ≤ 1 := le_trans (min_le_right _ _) (by simp [hfl0])
      omega
    · push Not at hb1
      have hfl1 : 1 ≤ Nat.floor b := one_le_nat_floor hb1
      have hm_le_b : (m : ℝ) ≤ b := by
        have h1 : m ≤ Nat.floor b := le_trans (min_le_right _ _) (by omega)
        exact le_trans (by exact_mod_cast h1) (Nat.floor_le (by positivity))
      have hb_le_T : b ≤ (T : ℝ) := by
        have hsqT : Real.sqrt (T : ℝ) ≤ (T : ℝ) := by
          have hT1 : (1 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
          have : Real.sqrt (T : ℝ) ^ 2 = (T : ℝ) := Real.sq_sqrt hT_pos.le
          nlinarith [Real.sqrt_nonneg (T : ℝ)]
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := by
          have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
          linarith
        dsimp [b]
        exact le_trans (div_le_self (Real.sqrt_nonneg _) hd1) hsqT
      exact_mod_cast le_trans hm_le_b hb_le_T
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  let α : Fin m → ℝ := fun _ => (Real.sqrt (m : ℝ))⁻¹
  let a : ℝ := (Real.sqrt (m : ℝ))⁻¹
  have ha_ge : (d : ℝ)⁻¹ ≤ a := by
    have hmd_r : (m : ℝ) ≤ (d : ℝ) := by exact_mod_cast (by omega : m ≤ d)
    have hsm_le_d : Real.sqrt (m : ℝ) ≤ (d : ℝ) := by
      have : (m : ℝ) ≤ (d : ℝ) ^ 2 := by
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := by
          have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
          linarith
        nlinarith
      nlinarith [Real.sq_sqrt hm_pos.le, Real.sqrt_nonneg (m : ℝ)]
    exact inv_anti₀ (Real.sqrt_pos.mpr hm_pos) hsm_le_d
  have hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1 := by
    have hsq : ∀ i : Fin m, α i ^ 2 = (m : ℝ)⁻¹ := fun _ => by
      dsimp [α]; rw [inv_pow, Real.sq_sqrt hm_pos.le]
    simp_rw [hsq]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_inv_cancel₀ hm_pos.ne']
  have hδ_le : ∀ i : Fin m, blockDelta d m α i ≤ ((2 * (d : ℝ)) ^ 16)⁻¹ := by
    intro i
    unfold blockDelta
    split_ifs with hR
    · have htail_le : tailSq α i ≤ 1 := by
        unfold tailSq
        calc ∑ j : Fin m, (if i.1 < j.1 then α j ^ 2 else 0)
            ≤ ∑ j : Fin m, α j ^ 2 := Finset.sum_le_sum fun j _ => by by_cases hj : i.1 < j.1 <;> simp [hj, sq_nonneg]
          _ ≤ 1 := hα_sum
      have hpstar_ge : (d : ℝ) / 2 ≤ ((d - m + 1 : ℕ) : ℝ) := by
        have hnat : d ≤ 2 * (d - m + 1) := by omega
        have hr : (d : ℝ) ≤ 2 * ((d - m + 1 : ℕ) : ℝ) := by exact_mod_cast hnat
        linarith
      have hm_le_M : (m : ℝ) ≤ M :=
        le_trans (by exact_mod_cast min_le_left _ _) (Nat.floor_le (by linarith))
      have hαi_sq : α i ^ 2 = (m : ℝ)⁻¹ := by dsimp [α]; rw [inv_pow, Real.sq_sqrt hm_pos.le]
      have hexp_arg : 16 * Real.log (2 * (d : ℝ)) ≤
          ((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i) := by
        have h1 : (d : ℝ) / (4 * M) = 16 * Real.log (2 * (d : ℝ)) := by
          dsimp [M]; field_simp [hd_pos.ne']; ring
        have h2 : (d : ℝ) / (4 * M) ≤ (d : ℝ) / (4 * (m : ℝ)) :=
          div_le_div_of_nonneg_left hd_pos.le (by positivity) (by linarith)
        have h3 : (d : ℝ) / (4 * (m : ℝ)) ≤ ((d - m + 1 : ℕ) : ℝ) * (m : ℝ)⁻¹ / (2 * 1) := by
          have : ((d - m + 1 : ℕ) : ℝ) * (m : ℝ)⁻¹ / (2 * 1) =
              ((d - m + 1 : ℕ) : ℝ) / (2 * (m : ℝ)) := by ring
          rw [this]
          have : (d : ℝ) / (4 * (m : ℝ)) = ((d : ℝ) / 2) / (2 * (m : ℝ)) := by ring
          rw [this]
          exact div_le_div_of_nonneg_right hpstar_ge (by positivity)
        have h4 : ((d - m + 1 : ℕ) : ℝ) * (m : ℝ)⁻¹ / (2 * 1) ≤
            ((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i) := by
          rw [hαi_sq]
          exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by linarith)
        linarith
      calc Real.exp (-((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i))
          = Real.exp (-(((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i))) := by congr 1; ring
        _ ≤ Real.exp (-(16 * Real.log (2 * (d : ℝ)))) := Real.exp_le_exp.mpr (by linarith)
        _ = ((2 * (d : ℝ)) ^ 16)⁻¹ := by
            rw [Real.exp_neg, show (16 : ℝ) * Real.log (2 * (d : ℝ)) = ((16 : ℕ) : ℝ) * Real.log (2 * (d : ℝ)) by norm_num, ← Real.log_pow, Real.exp_log (by positivity)]
    · positivity
  have hmin_bound := prop_weighted_blocks_minimax hm1 hmT hmd2 hd ha_ge (fun _ => le_rfl) hα_sum hδ_le le_rfl
  -- Compare `((1/10000) / 12) * min (a * T) (d * √(m * T))` with `rhs`.
  suffices hcmp :
      ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) *
        min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
          ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) ≤
      ((1 / 10000 : ℝ) / 12) * min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) by
    have h1 := le_trans hcmp hmin_bound
    exact ⟨h1, le_trans h1 (adversarialMinimaxRestricted_le_adversarialMinimax d T)⟩
  have h128_ge1 : (1 : ℝ) ≤ Real.sqrt 128 := by
    rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt (by norm_num)
  by_cases hb1 : b ≤ 1
  · -- `b ≤ 1`: `m = 1` and `min (a * T) (d * √(m * T)) = T`.
    have hm_eq1 : m = 1 := by
      have hfl : Nat.floor b ≤ 1 := by exact_mod_cast le_trans (Nat.floor_le (by positivity)) hb1
      have hmax : max 1 (Nat.floor b) = 1 := by omega
      have hM1 : 1 ≤ Nat.floor M := one_le_nat_floor (by linarith)
      dsimp [m]; omega
    have hmin_T : min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) = (T : ℝ) := by
      have ha1 : a = 1 := by dsimp [a]; rw [hm_eq1]; simp
      have hm1r : (m : ℝ) = 1 := by exact_mod_cast hm_eq1
      rw [ha1, one_mul, hm1r, one_mul]
      apply min_eq_left
      have hsqT : Real.sqrt (T : ℝ) ≤ (d : ℝ) := (div_le_one hd_pos).mp hb1
      have := mul_le_mul_of_nonneg_right hsqT (Real.sqrt_nonneg (T : ℝ))
      rwa [Real.mul_self_sqrt hT_pos.le] at this
    rw [hmin_T]
    have hmin_le : min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) ≤ (T : ℝ) :=
      min_le_left _ _
    have hcoef : (1 / 10000 : ℝ) / (12 * Real.sqrt 128) ≤ (1 / 10000 : ℝ) / 12 := by
      apply div_le_div_of_nonneg_left (by norm_num) (by norm_num)
      nlinarith
    have hmin_nn : 0 ≤ min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) := by
      apply le_min hT_pos.le
      apply le_min (by positivity) (by positivity)
    exact mul_le_mul hcoef hmin_le hmin_nn (by norm_num)
  · -- `1 < b`: `m = min ⌊M⌋ ⌊b⌋`, `min(M, b)/2 ≤ m ≤ b`.
    push Not at hb1
    have hm_le_b : (m : ℝ) ≤ b := by
      have hfl1 : 1 ≤ Nat.floor b := one_le_nat_floor hb1.le
      have h1 : m ≤ Nat.floor b := le_trans (min_le_right _ _) (by omega)
      exact le_trans (by exact_mod_cast h1) (Nat.floor_le (by positivity))
    have hm_ge_half : min M b / 2 ≤ (m : ℝ) := by
      have hM_half : M / 2 ≤ (Nat.floor M : ℝ) := half_le_nat_floor (by linarith)
      have hb_half : b / 2 ≤ (Nat.floor b : ℝ) := half_le_nat_floor hb1.le
      have hfl1 : 1 ≤ Nat.floor b := one_le_nat_floor hb1.le
      have hm_eq : m = min (Nat.floor M) (Nat.floor b) := by
        dsimp [m]; congr 1; exact max_eq_right hfl1
      rw [hm_eq, Nat.cast_min]
      rw [min_div_two]
      exact min_le_min hM_half hb_half
    have hmin_eq : min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) =
        (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) := by
      apply min_eq_right
      have hsq : ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) ^ 2 ≤ (a * (T : ℝ)) ^ 2 := by
        rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
        dsimp [a]
        rw [inv_pow, Real.sq_sqrt hm_pos.le]
        have hdm : (d : ℝ) * (m : ℝ) ≤ Real.sqrt (T : ℝ) := by
          have := (le_div_iff₀ hd_pos).mp hm_le_b
          linarith
        have hdm_sq : ((d : ℝ) * (m : ℝ)) ^ 2 ≤ (T : ℝ) := by
          have := mul_le_mul hdm hdm (by positivity) (Real.sqrt_nonneg _)
          rwa [Real.mul_self_sqrt hT_pos.le, ← sq] at this
        have hdiv : (d : ℝ) ^ 2 * (m : ℝ) ≤ (m : ℝ)⁻¹ * (T : ℝ) := by
          rw [le_inv_mul_iff₀ hm_pos]
          linarith [show (m : ℝ) * ((d : ℝ) ^ 2 * (m : ℝ)) = ((d : ℝ) * (m : ℝ)) ^ 2 by ring]
        nlinarith [hT_pos]
      exact le_of_sq_le_of_nonneg (mul_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg (m : ℝ))) hT_pos.le) hsq
    rw [hmin_eq]
    -- Show `(1 / √128) * min (√d T^{3/4}) (d^{3/2} √T / √log(2d)) ≤ d √(m T)`.
    have hcore : (1 / Real.sqrt 128) * min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
          ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) ≤
        (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) := by
      have hsqrt_le : Real.sqrt (min M b / 2 * (T : ℝ)) ≤ Real.sqrt ((m : ℝ) * (T : ℝ)) :=
        Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right hm_ge_half hT_pos.le)
      -- Split on `M ≤ b` vs `b ≤ M`.
      rcases le_total M b with hMb | hbM
      · have hminM : min M b = M := min_eq_left hMb
        have hval : (d : ℝ) * Real.sqrt (M / 2 * (T : ℝ)) =
            (1 / Real.sqrt 128) * ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) /
              Real.sqrt (Real.log (2 * (d : ℝ)))) := by
          have hsq_eq : ((d : ℝ) * Real.sqrt (M / 2 * (T : ℝ))) ^ 2 =
              ((1 / Real.sqrt 128) * ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) /
                Real.sqrt (Real.log (2 * (d : ℝ))))) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, div_pow, div_pow, one_pow,
              Real.sq_sqrt (by norm_num), mul_pow, Real.sq_sqrt hT_pos.le,
              Real.sq_sqrt (by linarith), ← Real.rpow_natCast ((d : ℝ) ^ ((3 : ℝ) / 2)) 2,
              ← Real.rpow_mul hd_pos.le,
              show ((3 : ℝ) / 2) * ((2 : ℕ) : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
            dsimp [M]; field_simp [hd_pos.ne', (show Real.log (2 * (d : ℝ)) ≠ 0 by linarith)]; ring
          exact eq_of_sq_eq_of_nonneg (by positivity) (by positivity) hsq_eq
        calc (1 / Real.sqrt 128) * min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
              ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))
            ≤ (1 / Real.sqrt 128) * ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) /
                Real.sqrt (Real.log (2 * (d : ℝ)))) :=
              mul_le_mul_of_nonneg_left (min_le_right _ _) (by positivity)
          _ = (d : ℝ) * Real.sqrt (M / 2 * (T : ℝ)) := hval.symm
          _ = (d : ℝ) * Real.sqrt (min M b / 2 * (T : ℝ)) := by rw [hminM]
          _ ≤ (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) := mul_le_mul_of_nonneg_left hsqrt_le hd_pos.le
      · have hminb : min M b = b := min_eq_right hbM
        have hval : (d : ℝ) * Real.sqrt (b / 2 * (T : ℝ)) =
            (1 / Real.sqrt 2) * (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) := by
          have hsq_eq : ((d : ℝ) * Real.sqrt (b / 2 * (T : ℝ))) ^ 2 =
              ((1 / Real.sqrt 2) * (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, div_pow, one_pow,
              Real.sq_sqrt (by norm_num), mul_pow, Real.sq_sqrt hd_pos.le,
              ← Real.rpow_natCast ((T : ℝ) ^ ((3 : ℝ) / 4)) 2,
              ← Real.rpow_mul hT_pos.le, show ((3 : ℝ) / 4) * ((2 : ℕ) : ℝ) = 1 + 1 / 2 by norm_num,
              Real.rpow_add hT_pos, Real.rpow_one, ← Real.sqrt_eq_rpow]
            dsimp [b]; field_simp [hd_pos.ne']
          exact eq_of_sq_eq_of_nonneg (by positivity) (by positivity) hsq_eq
        have h128_2 : (1 / Real.sqrt 128 : ℝ) ≤ 1 / Real.sqrt 2 :=
          div_le_div_of_nonneg_left zero_le_one (Real.sqrt_pos.mpr (by norm_num))
            (Real.sqrt_le_sqrt (by norm_num))
        calc (1 / Real.sqrt 128) * min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
              ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))
            ≤ (1 / Real.sqrt 128) * (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) :=
              mul_le_mul_of_nonneg_left (min_le_left _ _) (by positivity)
          _ ≤ (1 / Real.sqrt 2) * (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) :=
              mul_le_mul_of_nonneg_right h128_2 (by positivity)
          _ = (d : ℝ) * Real.sqrt (b / 2 * (T : ℝ)) := hval.symm
          _ = (d : ℝ) * Real.sqrt (min M b / 2 * (T : ℝ)) := by rw [hminb]
          _ ≤ (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) := mul_le_mul_of_nonneg_left hsqrt_le hd_pos.le
    calc ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) *
          min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
            ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))))
        ≤ ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) *
            min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
              ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) :=
          mul_le_mul_of_nonneg_left (min_le_right _ _) (by positivity)
      _ = ((1 / 10000 : ℝ) / 12) * ((1 / Real.sqrt 128) *
            min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
              ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) := by ring
      _ ≤ ((1 / 10000 : ℝ) / 12) * ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) :=
          mul_le_mul_of_nonneg_left hcore (by norm_num)

/-- Theorem 2, Part 2 (Excess-horizon transition bound, Eq. (4)):
Put `M = d / (64 log(2d))` and `z = √T / (d M)`. If `d ≥ 4096, T ≥ 1, z ≥ 1`, then
`A_d(T) ≥ (10^-4 / 12) d √(T min {d / 256, M (1 + log z) / 8})`. -/
theorem thm_transition {d T : ℕ} (hd : 4096 ≤ d) (hT : 1 ≤ T)
    (hz : 1 ≤ Real.sqrt (T : ℝ) / ((d : ℝ) * ((d : ℝ) / (64 * Real.log (2 * (d : ℝ)))))) :
    let M : ℝ := (d : ℝ) / (64 * Real.log (2 * (d : ℝ)))
    let z : ℝ := Real.sqrt (T : ℝ) / ((d : ℝ) * M)
    let rhs := ((1 / 10000 : ℝ) / 12) * (d : ℝ) *
      Real.sqrt ((T : ℝ) * min ((d : ℝ) / 256) (M * (1 + Real.log z) / 8))
    rhs ≤ adversarialMinimaxRestricted d T ∧ rhs ≤ adversarialMinimax d T := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have hlog_ge : 1 ≤ Real.log (2 * (d : ℝ)) := one_le_log_two_mul hd
  have hlog_le : Real.log (2 * (d : ℝ)) ≤ (d : ℝ) / 256 := log_two_mul_le_div_256 hd
  let M : ℝ := (d : ℝ) / (64 * Real.log (2 * (d : ℝ)))
  have hM_ge4 : 4 ≤ M := by
    dsimp [M]; rw [le_div_iff₀ (by positivity)]; linarith
  have hM_pos : 0 < M := by linarith
  let z : ℝ := Real.sqrt (T : ℝ) / ((d : ℝ) * M)
  have hz1 : 1 ≤ z := hz
  have hz_pos : 0 < z := by linarith
  have hlogz_nn : 0 ≤ Real.log z := Real.log_nonneg hz1
  let target : ℝ := min ((d : ℝ) / 128) (M * (1 + Real.log z) / 4)
  have htarget_ge1 : 1 ≤ target := by
    dsimp [target]
    apply le_min
    · have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
      linarith
    · nlinarith
  let m : ℕ := Nat.floor target
  have hm1 : 1 ≤ m := one_le_nat_floor htarget_ge1
  have hm_le : (m : ℝ) ≤ target := Nat.floor_le (by linarith)
  have hm_ge : target / 2 ≤ (m : ℝ) := half_le_nat_floor htarget_ge1
  have hm_le_d128 : (m : ℝ) ≤ (d : ℝ) / 128 := le_trans hm_le (min_le_left _ _)
  have hmd2 : 2 * m ≤ d := by
    have : (2 * m : ℝ) ≤ (d : ℝ) := by linarith
    exact_mod_cast this
  have hT_eq : (T : ℝ) = ((d : ℝ) * M * z) ^ 2 := by
    have hsq : Real.sqrt (T : ℝ) = (d : ℝ) * M * z := by
      dsimp [z]; field_simp [hd_pos.ne', hM_pos.ne']
    rw [← Real.sq_sqrt hT_pos.le, hsq]
  have hmT : m ≤ T := by
    have hr : (m : ℝ) ≤ (T : ℝ) := by
      have hd1 : (1 : ℝ) ≤ (d : ℝ) := by
        have : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
        linarith
      have hMz : 1 ≤ M * z := by nlinarith
      have hdmz : (d : ℝ) ≤ (d : ℝ) * M * z := by nlinarith
      have hd2 : (d : ℝ) ≤ ((d : ℝ) * M * z) ^ 2 := by nlinarith
      rw [hT_eq]; linarith
    exact_mod_cast hr
  let q : ℝ := 64 * Real.log (2 * (d : ℝ)) / (d : ℝ)
  have hqM : q = M⁻¹ := by dsimp [q, M]; rw [inv_div]
  let α : Fin m → ℝ := fun i => Real.sqrt (q * (1 - q) ^ i.1)
  let a : ℝ := Real.sqrt (q * (1 - q) ^ (m - 1))
  have ⟨⟨hq0, hq14⟩, ha_le, hα_sum, hδ_le, ha_sq_lb⟩ := geom_weights_props hm1 hmd2 hd
  let x : ℝ := (m : ℝ) / M
  have hx_nn : 0 ≤ x := by positivity
  have hx_le_log : x ≤ (1 + Real.log z) / 4 := by
    have hm_le_r : (m : ℝ) ≤ M * (1 + Real.log z) / 4 := le_trans hm_le (min_le_right _ _)
    dsimp [x]; rw [div_le_iff₀ hM_pos]; linarith
  have h2x_le_log2d : 2 * x ≤ Real.log (2 * (d : ℝ)) := by
    dsimp [x, M]
    have h1 : 2 * ((m : ℝ) / ((d : ℝ) / (64 * Real.log (2 * (d : ℝ))))) =
        (128 * (m : ℝ) / (d : ℝ)) * Real.log (2 * (d : ℝ)) := by
      field_simp [hd_pos.ne', (show Real.log (2 * (d : ℝ)) ≠ 0 by linarith)]; ring
    rw [h1]
    have h2 : 128 * (m : ℝ) / (d : ℝ) ≤ 1 := by rw [div_le_one hd_pos]; linarith
    nlinarith
  have ha_sq_x : Real.exp (-2 * x) / M ≤ a ^ 2 := by
    have hqx : -2 * q * (m : ℝ) = -2 * x := by rw [hqM]; dsimp [x]; ring
    calc Real.exp (-2 * x) / M = q * Real.exp (-2 * q * (m : ℝ)) := by rw [hqx, hqM]; ring
      _ ≤ a ^ 2 := ha_sq_lb
  -- Bound 1: `a ≥ 1 / d`.
  have ha_ge : (d : ℝ)⁻¹ ≤ a := by
    have hsq : ((d : ℝ)⁻¹) ^ 2 ≤ a ^ 2 := by
      have hexp : (2 * (d : ℝ))⁻¹ ≤ Real.exp (-2 * x) := by
        calc (2 * (d : ℝ))⁻¹ = Real.exp (-Real.log (2 * (d : ℝ))) := by
              rw [Real.exp_neg, Real.exp_log (by positivity)]
          _ ≤ Real.exp (-2 * x) := Real.exp_le_exp.mpr (by linarith)
      have h1 : (2 * (d : ℝ) * M)⁻¹ ≤ Real.exp (-2 * x) / M := by
        rw [div_eq_mul_inv, show (2 * (d : ℝ) * M)⁻¹ = (2 * (d : ℝ))⁻¹ * M⁻¹ by rw [mul_inv]]
        exact mul_le_mul_of_nonneg_right hexp (inv_nonneg.mpr hM_pos.le)
      have h2 : ((d : ℝ)⁻¹) ^ 2 ≤ (2 * (d : ℝ) * M)⁻¹ := by
        have heq : (2 * (d : ℝ) * M)⁻¹ = 32 * Real.log (2 * (d : ℝ)) / (d : ℝ) ^ 2 := by
          dsimp [M]; field_simp [hd_pos.ne', (show Real.log (2 * (d : ℝ)) ≠ 0 by linarith)]; ring
        rw [heq, inv_pow, inv_eq_one_div]
        exact div_le_div_of_nonneg_right (by linarith) (sq_nonneg _)
      linarith
    nlinarith [Real.sqrt_nonneg (q * (1 - q) ^ (m - 1)), inv_nonneg.mpr hd_pos.le]
  -- Bound 2: `x * exp (2 * x) ≤ z ^ 2`, giving `d * √(m * T) ≤ a * T`.
  have hxexp : x * Real.exp (2 * x) ≤ z ^ 2 := by
    have hexp_half : Real.exp (1 / 2) ≤ 2 := by
      have h1 : (1 / 2 : ℝ) ≤ Real.exp (-(1 / 2)) := by
        have := Real.add_one_le_exp (-(1 / 2 : ℝ)); linarith
      rw [Real.exp_neg] at h1
      have h2 := (le_inv_comm₀ (by norm_num : (0 : ℝ) < 1 / 2) (Real.exp_pos (1 / 2))).mp h1
      norm_num at h2; exact h2
    have hexp_2x : Real.exp (2 * x) ≤ 2 * Real.sqrt z := by
      calc Real.exp (2 * x)
          ≤ Real.exp (1 / 2 + Real.log z / 2) := Real.exp_le_exp.mpr (by linarith)
        _ = Real.exp (1 / 2) * Real.exp (Real.log z / 2) := Real.exp_add _ _
        _ = Real.exp (1 / 2) * Real.sqrt z := by
            congr 1; rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hz_pos]; congr 1; ring
        _ ≤ 2 * Real.sqrt z := mul_le_mul_of_nonneg_right hexp_half (Real.sqrt_nonneg z)
    have h1logz : 1 + Real.log z ≤ z := by linarith [Real.log_le_sub_one_of_pos hz_pos]
    have hsqrtz : Real.sqrt z ≤ z := by
      have : Real.sqrt z ^ 2 = z := Real.sq_sqrt hz_pos.le
      nlinarith [Real.sqrt_nonneg z]
    calc x * Real.exp (2 * x)
        ≤ ((1 + Real.log z) / 4) * (2 * Real.sqrt z) :=
          mul_le_mul hx_le_log hexp_2x (Real.exp_pos _).le (by linarith)
      _ = (1 / 2) * (1 + Real.log z) * Real.sqrt z := by ring
      _ ≤ (1 / 2) * z * z := by
          have : (1 + Real.log z) * Real.sqrt z ≤ z * z :=
            mul_le_mul h1logz hsqrtz (Real.sqrt_nonneg z) hz_pos.le
          linarith
      _ ≤ z ^ 2 := by nlinarith
  have hmin_eq : (d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)) ≤ a * (T : ℝ) := by
    have hsq : ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) ^ 2 ≤ (a * (T : ℝ)) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
      have hdiv : (d : ℝ) ^ 2 * (m : ℝ) / (T : ℝ) ≤ a ^ 2 := by
        have h1 : (d : ℝ) ^ 2 * (m : ℝ) / (T : ℝ) = x / (M * z ^ 2) := by
          rw [hT_eq]; dsimp [x]; field_simp [hd_pos.ne', hM_pos.ne', hz_pos.ne']
        have h2 : x / (M * z ^ 2) ≤ Real.exp (-2 * x) / M := by
          rw [div_le_div_iff₀ (by positivity) hM_pos, show -2 * x = -(2 * x) by ring, Real.exp_neg]
          have hmul : x * M ≤ M * z ^ 2 * (Real.exp (2 * x))⁻¹ := by
            rw [← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _)]
            have := mul_le_mul_of_nonneg_left hxexp hM_pos.le
            linarith
          linarith
        linarith
      have hmul := (div_le_iff₀ hT_pos).mp hdiv
      have hmul2 := mul_le_mul_of_nonneg_right hmul hT_pos.le
      calc (d : ℝ) ^ 2 * ((m : ℝ) * (T : ℝ)) = (d : ℝ) ^ 2 * (m : ℝ) * (T : ℝ) := by ring
        _ ≤ a ^ 2 * (T : ℝ) * (T : ℝ) := hmul2
        _ = a ^ 2 * (T : ℝ) ^ 2 := by ring
    have ha_nn : 0 ≤ a := Real.sqrt_nonneg (q * (1 - q) ^ (m - 1))
    exact le_of_sq_le_of_nonneg (mul_nonneg ha_nn hT_pos.le) hsq
  have hmin_bound := prop_weighted_blocks_minimax hm1 hmT hmd2 hd ha_ge ha_le hα_sum hδ_le le_rfl
  rw [min_eq_right hmin_eq] at hmin_bound
  have htarget_half : target / 2 = min ((d : ℝ) / 256) (M * (1 + Real.log z) / 8) := by
    dsimp [target]
    rw [min_div_two]
    congr 1 <;> ring
  have hlb : ((1 / 10000 : ℝ) / 12) * (d : ℝ) *
        Real.sqrt ((T : ℝ) * min ((d : ℝ) / 256) (M * (1 + Real.log z) / 8)) ≤
      ((1 / 10000 : ℝ) / 12) * ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) := by
    rw [← htarget_half, mul_assoc]
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) hd_pos.le) (by norm_num)
    rw [mul_comm (T : ℝ)]
    exact mul_le_mul_of_nonneg_right hm_ge hT_pos.le
  have h1 := le_trans hlb hmin_bound
  exact ⟨h1, le_trans h1 (adversarialMinimaxRestricted_le_adversarialMinimax d T)⟩

/-- Theorem 2, Part 3 (Fourth-power horizon `T = d^4`, Eq. (5)):
There exists an absolute constant `c > 0` such that for all `d ≥ 4096`,
`A_d(d^4) ≥ c d^{7/2} √(log log d / log d)` (even on `1/8`-Lipschitz losses with a common minimizer). -/
theorem thm_fourth :
    ∃ c : ℝ, 0 < c ∧ ∀ d : ℕ, 4096 ≤ d →
      let rhs := c * (d : ℝ) ^ ((7 : ℝ) / 2) *
        Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ))
      rhs ≤ adversarialMinimaxRestricted d (d ^ 4) ∧ rhs ≤ adversarialMinimax d (d ^ 4) := by
  refine ⟨(1 / 10000 : ℝ) / 384, by norm_num, fun d hd => ?_⟩
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hd_ge : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hT1 : 1 ≤ d ^ 4 := Nat.one_le_pow 4 d (by omega)
  have hlog_d : 1 ≤ Real.log (d : ℝ) := one_le_log_d hd
  have hlog_2d : 1 ≤ Real.log (2 * (d : ℝ)) := one_le_log_two_mul hd
  let M : ℝ := (d : ℝ) / (64 * Real.log (2 * (d : ℝ)))
  have hM_pos : 0 < M := by dsimp [M]; positivity
  have hz_eq : Real.sqrt ((d ^ 4 : ℕ) : ℝ) / ((d : ℝ) * M) = 64 * Real.log (2 * (d : ℝ)) := by
    have hsq : Real.sqrt ((d ^ 4 : ℕ) : ℝ) = (d : ℝ) ^ 2 := by
      push_cast
      rw [show (d : ℝ) ^ 4 = ((d : ℝ) ^ 2) ^ 2 by ring, Real.sqrt_sq (sq_nonneg _)]
    rw [hsq]
    dsimp [M]
    field_simp [hd_pos.ne', (show Real.log (2 * (d : ℝ)) ≠ 0 by linarith)]
  have hz1 : 1 ≤ Real.sqrt ((d ^ 4 : ℕ) : ℝ) / ((d : ℝ) * M) := by
    rw [hz_eq]; linarith
  have htrans := thm_transition (T := d ^ 4) hd hT1 hz1
  dsimp only at htrans ⊢
  rw [hz_eq] at htrans
  -- Lower bound `min (d / 256) (M * (1 + log (64 log(2d))) / 8) ≥ (1 / 1024) * d * (log log d / log d)`.
  have hloglog_nn : 0 ≤ Real.log (Real.log (d : ℝ)) := Real.log_nonneg hlog_d
  have hloglog_le : Real.log (Real.log (d : ℝ)) ≤ Real.log (d : ℝ) := by
    linarith [Real.log_le_sub_one_of_pos (by linarith : (0 : ℝ) < Real.log (d : ℝ))]
  have hmin_ge : (d : ℝ) * (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) / 1024 ≤
      min ((d : ℝ) / 256) (M * (1 + Real.log (64 * Real.log (2 * (d : ℝ)))) / 8) := by
    apply le_min
    · have hfrac : Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ) ≤ 1 :=
        (div_le_one (by linarith)).mpr hloglog_le
      nlinarith
    · have hlog2d_le : Real.log (2 * (d : ℝ)) ≤ 2 * Real.log (d : ℝ) := by
        have h1 : 2 * (d : ℝ) ≤ (d : ℝ) ^ 2 := by nlinarith
        calc Real.log (2 * (d : ℝ)) ≤ Real.log ((d : ℝ) ^ 2) := Real.log_le_log (by positivity) h1
          _ = 2 * Real.log (d : ℝ) := by rw [Real.log_pow]; norm_num
      have hnum : Real.log (Real.log (d : ℝ)) ≤ 1 + Real.log (64 * Real.log (2 * (d : ℝ))) := by
        have h1 : Real.log (d : ℝ) ≤ 64 * Real.log (2 * (d : ℝ)) := by
          have : Real.log (d : ℝ) ≤ Real.log (2 * (d : ℝ)) := Real.log_le_log hd_pos (by linarith)
          linarith
        have h2 := Real.log_le_log (by linarith) h1
        linarith
      have hM_ge : (d : ℝ) / (128 * Real.log (d : ℝ)) ≤ M := by
        dsimp [M]
        exact div_le_div_of_nonneg_left hd_pos.le (by positivity) (by linarith)
      calc (d : ℝ) * (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) / 1024
          = ((d : ℝ) / (128 * Real.log (d : ℝ))) * Real.log (Real.log (d : ℝ)) / 8 := by ring
        _ ≤ M * (1 + Real.log (64 * Real.log (2 * (d : ℝ)))) / 8 := by
            gcongr
  -- Combine with `htrans`.
  have hrhs_le : ((1 / 10000 : ℝ) / 384) * (d : ℝ) ^ ((7 : ℝ) / 2) *
        Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) ≤
      ((1 / 10000 : ℝ) / 12) * (d : ℝ) *
        Real.sqrt (((d ^ 4 : ℕ) : ℝ) * min ((d : ℝ) / 256) (M * (1 + Real.log (64 * Real.log (2 * (d : ℝ)))) / 8)) := by
    have hsqrt_id : (d : ℝ) * Real.sqrt (((d ^ 4 : ℕ) : ℝ) *
          ((d : ℝ) * (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) / 1024)) =
        (1 / 32 : ℝ) * (d : ℝ) ^ ((7 : ℝ) / 2) *
          Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) := by
      have hsq_eq : ((d : ℝ) * Real.sqrt (((d ^ 4 : ℕ) : ℝ) *
            ((d : ℝ) * (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) / 1024))) ^ 2 =
          ((1 / 32 : ℝ) * (d : ℝ) ^ ((7 : ℝ) / 2) *
            Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ))) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, mul_pow,
          Real.sq_sqrt (by positivity), ← Real.rpow_natCast ((d : ℝ) ^ ((7 : ℝ) / 2)) 2,
          ← Real.rpow_mul hd_pos.le,
          show ((7 : ℝ) / 2) * ((2 : ℕ) : ℝ) = ((7 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
        push_cast; ring
      exact eq_of_sq_eq_of_nonneg (by positivity) (by positivity) hsq_eq
    calc ((1 / 10000 : ℝ) / 384) * (d : ℝ) ^ ((7 : ℝ) / 2) *
          Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ))
        = ((1 / 10000 : ℝ) / 12) * ((1 / 32 : ℝ) * (d : ℝ) ^ ((7 : ℝ) / 2) *
            Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ))) := by ring
      _ = ((1 / 10000 : ℝ) / 12) * ((d : ℝ) * Real.sqrt (((d ^ 4 : ℕ) : ℝ) *
            ((d : ℝ) * (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ)) / 1024))) := by rw [hsqrt_id]
      _ ≤ ((1 / 10000 : ℝ) / 12) * (d : ℝ) *
            Real.sqrt (((d ^ 4 : ℕ) : ℝ) * min ((d : ℝ) / 256) (M * (1 + Real.log (64 * Real.log (2 * (d : ℝ)))) / 8)) := by
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
            (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left hmin_ge (by positivity))) hd_pos.le) (by norm_num)
  exact ⟨le_trans hrhs_le htrans.1, le_trans hrhs_le htrans.2⟩

end HeadlineLowerBounds

end ML2BCO
