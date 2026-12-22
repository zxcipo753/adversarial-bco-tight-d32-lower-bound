module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.MeasureTheory.Measure.WithDensity
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

@[expose] public section

/-!
# Scalar Feedback Channel & Information-Theoretic Inequalities

Formalizes Section 3.1 (Lemma 8, Eq. (16) Pinsker, Eq. (23) second-moment Hellinger-KL):
- Channel map `g_s(u) = u + s u (1 - u)` on `[0, 1]` for `s ∈ [0, 1/2]`
- Explicit inverse `u_s(z)` and density `p_s(z) = ((1 + s)^2 - 4 s z)^{-1/2}`
- Exact pushforward identity `Measure.map (g_s) unif01 = unif01.withDensity (ofReal ∘ p_s)`
- Density bounds `2/3 ≤ p_s(z) ≤ 2`, Lipschitzness `|p_s(z) - p_t(z)| ≤ 6 |s - t|`, and
  KL upper bound `KL(ν_s || ν_t) ≤ 54 (s - t)^2`
- General Pinsker inequality `|E_P V - E_Q V| ≤ b √(KL(P||Q) / 2)` for `0 ≤ V ≤ b`
- General second-moment KL inequality `|E_P V - E_Q V| ≤ √(2(E_P V^2 + E_Q V^2)) √(KL(P||Q))`
-/

namespace ML2BCO

open MeasureTheory Set Filter Topology

section ScalarChannel

/-- Uniform probability measure on `[0, 1]`. -/
noncomputable def unif01 : Measure ℝ :=
  volume.restrict (Icc (0 : ℝ) 1)

instance : IsProbabilityMeasure unif01 := by
  constructor
  simp [unif01, Real.volume_Icc]

/-- The channel map `g_s(u) = u + s u (1 - u)`. -/
def channelMap (s u : ℝ) : ℝ :=
  u + s * u * (1 - u)

/-- Discriminant `(1 + s)^2 - 4 s z` appearing in the channel density. -/
def channelDisc (s z : ℝ) : ℝ :=
  (1 + s) ^ 2 - 4 * s * z

/-- Density `p_s(z) = ((1 + s)^2 - 4 s z)^{-1/2}` on `[0, 1]`. -/
noncomputable def channelDensity (s z : ℝ) : ℝ :=
  (Real.sqrt (channelDisc s z))⁻¹

/-- Inverse `u_s(z) = g_s^{-1}(z)` on `[0, 1]`. -/
noncomputable def channelInv (s z : ℝ) : ℝ :=
  if s = 0 then z else (1 + s - Real.sqrt (channelDisc s z)) / (2 * s)

lemma channelMap_zero (s : ℝ) : channelMap s 0 = 0 := by
  simp [channelMap]

lemma channelMap_one (s : ℝ) : channelMap s 1 = 1 := by
  simp [channelMap]

lemma channelMap_mem_Icc {s u : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1) : channelMap s u ∈ Icc (0 : ℝ) 1 := by
  unfold channelMap
  have h1u : 0 ≤ 1 - u := by linarith
  have hterm : 0 ≤ s * u * (1 - u) := mul_nonneg (mul_nonneg hs0 hu0) h1u
  constructor
  · linarith
  · have h1 : s * u * (1 - u) ≤ 1 - u := by
      have hsu : s * u ≤ 1 := by nlinarith
      nlinarith
    linarith

lemma channelMap_strictMono {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) :
    StrictMonoOn (channelMap s) (Icc (0 : ℝ) 1) := by
  intro u hu v hv huv
  unfold channelMap
  have hdiff : (v + s * v * (1 - v)) - (u + s * u * (1 - u)) =
      (v - u) * (1 + s * (1 - u - v)) := by ring
  have hpos : 0 < 1 + s * (1 - u - v) := by
    have : -1 ≤ 1 - u - v := by linarith [hu.2, hv.2]
    nlinarith
  nlinarith

lemma channelDisc_bounds {s z : ℝ} (hs0 : 0 ≤ s)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    (1 - s) ^ 2 ≤ channelDisc s z ∧ channelDisc s z ≤ (1 + s) ^ 2 := by
  unfold channelDisc
  constructor <;> nlinarith

lemma channelDisc_pos {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) : 1 / 4 ≤ channelDisc s z := by
  have h := (channelDisc_bounds hs0 hz0 hz1).1
  nlinarith

lemma sqrt_channelDisc_bounds {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    1 / 2 ≤ Real.sqrt (channelDisc s z) ∧ Real.sqrt (channelDisc s z) ≤ 3 / 2 := by
  have h := channelDisc_bounds hs0 hz0 hz1
  constructor
  · calc (1 / 2 : ℝ) = Real.sqrt ((1 / 2 : ℝ) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
      _ ≤ Real.sqrt (channelDisc s z) := Real.sqrt_le_sqrt (by nlinarith)
  · calc Real.sqrt (channelDisc s z)
        ≤ Real.sqrt ((3 / 2 : ℝ) ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      _ = 3 / 2 := Real.sqrt_sq (by norm_num)

lemma channelDensity_bounds {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    2 / 3 ≤ channelDensity s z ∧ channelDensity s z ≤ 2 := by
  unfold channelDensity
  have h := sqrt_channelDisc_bounds hs0 hs1 hz0 hz1
  have hpos : 0 < Real.sqrt (channelDisc s z) := by linarith
  constructor
  · rw [show (2 / 3 : ℝ) = (3 / 2 : ℝ)⁻¹ by norm_num]
    exact (inv_le_inv₀ (by norm_num) hpos).mpr h.2
  · rw [show (2 : ℝ) = (1 / 2 : ℝ)⁻¹ by norm_num]
    exact (inv_le_inv₀ hpos (by norm_num)).mpr h.1

lemma channelDisc_comp_channelMap (s u : ℝ) :
    channelDisc s (channelMap s u) = (1 + s * (1 - 2 * u)) ^ 2 := by
  unfold channelDisc channelMap
  ring

lemma channelInv_channelMap {s u : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hu1 : u ≤ 1) :
    channelInv s (channelMap s u) = u := by
  unfold channelInv
  split_ifs with hs
  · subst hs; simp [channelMap]
  · have hspos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm hs)
    rw [channelDisc_comp_channelMap]
    have hw : 0 ≤ 1 + s * (1 - 2 * u) := by
      have : -1 ≤ 1 - 2 * u := by linarith
      nlinarith
    rw [Real.sqrt_sq hw]
    field_simp [hspos.ne']
    ring

lemma channelMap_channelInv {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    channelMap s (channelInv s z) = z := by
  unfold channelInv
  split_ifs with hs
  · subst hs; simp [channelMap]
  · have hspos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm hs)
    have hd : 0 ≤ channelDisc s z := le_trans (by norm_num) (channelDisc_pos hs0 hs1 hz0 hz1)
    unfold channelMap
    set w := Real.sqrt (channelDisc s z)
    have hw2 : w ^ 2 = (1 + s) ^ 2 - 4 * s * z := Real.sq_sqrt hd
    have hcalc : (1 + s - w) / (2 * s) + s * ((1 + s - w) / (2 * s)) *
        (1 - (1 + s - w) / (2 * s)) = ((1 + s) ^ 2 - w ^ 2) / (4 * s) := by
      field_simp [hspos.ne']
      ring
    rw [hcalc, hw2]
    field_simp [hspos.ne']
    ring

lemma channelInv_mem_Icc {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    channelInv s z ∈ Icc (0 : ℝ) 1 := by
  unfold channelInv
  split_ifs with hs
  · exact ⟨hz0, hz1⟩
  · have hspos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm hs)
    have hb := channelDisc_bounds hs0 hz0 hz1
    have hlo : 1 - s ≤ Real.sqrt (channelDisc s z) := by
      calc 1 - s = Real.sqrt ((1 - s) ^ 2) := (Real.sqrt_sq (by linarith)).symm
        _ ≤ Real.sqrt (channelDisc s z) := Real.sqrt_le_sqrt hb.1
    have hhi : Real.sqrt (channelDisc s z) ≤ 1 + s := by
      calc Real.sqrt (channelDisc s z) ≤ Real.sqrt ((1 + s) ^ 2) := Real.sqrt_le_sqrt hb.2
        _ = 1 + s := Real.sqrt_sq (by linarith)
    constructor
    · exact div_nonneg (by linarith) (by linarith)
    · rw [div_le_one (by linarith)]
      linarith

lemma channelInv_zero (s : ℝ) (hs0 : 0 ≤ s) : channelInv s 0 = 0 := by
  unfold channelInv channelDisc
  split_ifs with hs
  · rfl
  · simp [Real.sqrt_sq (by linarith : 0 ≤ 1 + s)]

lemma channelInv_one {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) : channelInv s 1 = 1 := by
  unfold channelInv channelDisc
  split_ifs with hs
  · rfl
  · have h : (1 + s) ^ 2 - 4 * s * 1 = (1 - s) ^ 2 := by ring
    rw [h, Real.sqrt_sq (by linarith : 0 ≤ 1 - s)]
    have hspos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm hs)
    field_simp [hspos.ne']
    ring

lemma hasDerivAt_channelInv {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    HasDerivAt (channelInv s) (channelDensity s z) z := by
  unfold channelInv channelDensity
  split_ifs with hs
  · subst hs
    simpa [channelDisc] using hasDerivAt_id' z
  · have hspos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm hs)
    have hd_pos : 0 < channelDisc s z := lt_of_lt_of_le (by norm_num) (channelDisc_pos hs0 hs1 hz0 hz1)
    have hdisc : HasDerivAt (channelDisc s) (-4 * s) z := by
      unfold channelDisc
      have h1 : HasDerivAt (fun x : ℝ => (1 + s) ^ 2 - 4 * s * x) (0 - 4 * s * 1) z :=
        (hasDerivAt_const z _).sub (((hasDerivAt_const z _).mul (hasDerivAt_id z)).congr_deriv (by ring))
      simpa using h1
    have hsqrt : HasDerivAt (fun x => Real.sqrt (channelDisc s x))
        (1 / (2 * Real.sqrt (channelDisc s z)) * (-4 * s)) z :=
      (Real.hasDerivAt_sqrt hd_pos.ne').comp z hdisc
    have hnum : HasDerivAt (fun x => 1 + s - Real.sqrt (channelDisc s x))
        (0 - 1 / (2 * Real.sqrt (channelDisc s z)) * (-4 * s)) z :=
      (hasDerivAt_const z _).sub hsqrt
    have hdiv := hnum.div_const (2 * s)
    refine hdiv.congr_deriv ?_
    have hsq_ne : Real.sqrt (channelDisc s z) ≠ 0 := (Real.sqrt_pos.mpr hd_pos).ne'
    field_simp [hspos.ne', hsq_ne]
    ring

lemma continuousOn_channelDensity {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) :
    ContinuousOn (channelDensity s) (Icc (0 : ℝ) 1) := by
  unfold channelDensity channelDisc
  apply ContinuousOn.inv₀
  · apply ContinuousOn.sqrt
    exact (continuousOn_const.sub (continuousOn_const.mul continuousOn_id))
  · intro z hz
    have hd := channelDisc_pos hs0 hs1 hz.1 hz.2
    unfold channelDisc at hd
    exact (Real.sqrt_pos.mpr (by linarith)).ne'

lemma integral_channelDensity_Icc {s a : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    ∫ z in (0 : ℝ)..a, channelDensity s z = channelInv s a := by
  have hint : IntervalIntegrable (channelDensity s) volume 0 a := by
    apply ContinuousOn.intervalIntegrable
    rw [uIcc_of_le ha0]
    exact (continuousOn_channelDensity hs0 hs1).mono (fun z hz => ⟨hz.1, le_trans hz.2 ha1⟩)
  have hderiv : ∀ x ∈ uIcc (0 : ℝ) a, HasDerivAt (channelInv s) (channelDensity s x) x := by
    intro x hx
    rw [uIcc_of_le ha0] at hx
    exact hasDerivAt_channelInv hs0 hs1 hx.1 (le_trans hx.2 ha1)
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  rw [hftc, channelInv_zero s hs0, sub_zero]

lemma integral_channelDensity_one {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) :
    ∫ z in (0 : ℝ)..1, channelDensity s z = 1 := by
  rw [integral_channelDensity_Icc hs0 hs1 zero_le_one le_rfl, channelInv_one hs0 hs1]

/-- Exact pushforward law of `g_s(U)` for `U ~ Unif[0, 1]`: it has density `p_s(z)` w.r.t.
`unif01`. -/
lemma map_channelMap_unif01 {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) :
    Measure.map (channelMap s) unif01 =
      unif01.withDensity (fun z => ENNReal.ofReal (channelDensity s z)) := by
  have hmeas_g : Measurable (channelMap s) := by
    unfold channelMap
    fun_prop
  have hmeas_p : Measurable (fun z => ENNReal.ofReal (channelDensity s z)) := by
    unfold channelDensity channelDisc
    fun_prop
  have : IsFiniteMeasure (Measure.map (channelMap s) unif01) :=
    Measure.isFiniteMeasure_map unif01 (channelMap s)
  have htot : (unif01.withDensity (fun z => ENNReal.ofReal (channelDensity s z))) univ = 1 := by
    rw [withDensity_apply _ MeasurableSet.univ, setLIntegral_univ]
    have hnn : ∀ z ∈ Icc (0 : ℝ) 1, 0 ≤ channelDensity s z :=
      fun z hz => le_trans (by norm_num) (channelDensity_bounds hs0 hs1 hz.1 hz.2).1
    have hint : IntegrableOn (channelDensity s) (Icc (0 : ℝ) 1) volume :=
      (continuousOn_channelDensity hs0 hs1).integrableOn_Icc
    rw [unif01, ← ofReal_integral_eq_lintegral_ofReal hint
      ((ae_restrict_iff' measurableSet_Icc).mpr (Filter.Eventually.of_forall hnn))]
    have heq : ∫ z in Icc (0 : ℝ) 1, channelDensity s z = ∫ z in (0 : ℝ)..1, channelDensity s z := by
      rw [intervalIntegral.integral_of_le zero_le_one, MeasureTheory.integral_Icc_eq_integral_Ioc]
    rw [heq, integral_channelDensity_one hs0 hs1, ENNReal.ofReal_one]
  have : IsProbabilityMeasure
      (unif01.withDensity (fun z => ENNReal.ofReal (channelDensity s z))) := ⟨htot⟩
  refine Measure.ext_of_Iic _ _ fun a => ?_
  rw [Measure.map_apply hmeas_g measurableSet_Iic,
    withDensity_apply _ measurableSet_Iic]
  by_cases ha0 : a < 0
  · have hpre : channelMap s ⁻¹' Iic a ∩ Icc (0 : ℝ) 1 = ∅ := by
      ext u
      simp only [mem_inter_iff, mem_preimage, mem_Iic, mem_Icc, mem_empty_iff_false, iff_false]
      rintro ⟨hle, hu0, hu1⟩
      have hm := (channelMap_mem_Icc hs0 hs1 hu0 hu1).1
      linarith
    have hinter : Iic a ∩ Icc (0 : ℝ) 1 = ∅ := by
      ext z
      simp only [mem_inter_iff, mem_Iic, mem_Icc, mem_empty_iff_false, iff_false]
      rintro ⟨h1, h2, _⟩
      linarith
    rw [unif01, Measure.restrict_apply (hmeas_g measurableSet_Iic), hpre, measure_empty]
    rw [Measure.restrict_restrict measurableSet_Iic, hinter, Measure.restrict_empty, lintegral_zero_measure]
  · push Not at ha0
    by_cases ha1 : 1 ≤ a
    · have hsub1 : Icc (0 : ℝ) 1 ⊆ channelMap s ⁻¹' Iic a := fun u hu =>
        le_trans (channelMap_mem_Icc hs0 hs1 hu.1 hu.2).2 ha1
      have hsub2 : Icc (0 : ℝ) 1 ⊆ Iic a := fun z hz => le_trans hz.2 ha1
      rw [unif01, Measure.restrict_apply (hmeas_g measurableSet_Iic),
        inter_eq_right.mpr hsub1, Real.volume_Icc, sub_zero, ENNReal.ofReal_one]
      rw [Measure.restrict_restrict measurableSet_Iic, inter_eq_right.mpr hsub2]
      have htot' : ∫⁻ z in Icc (0 : ℝ) 1, ENNReal.ofReal (channelDensity s z) = 1 := by
        simpa [unif01, withDensity_apply _ MeasurableSet.univ] using htot
      exact htot'.symm
    · push Not at ha1
      have hpre : channelMap s ⁻¹' Iic a ∩ Icc (0 : ℝ) 1 = Icc (0 : ℝ) (channelInv s a) := by
        ext u
        simp only [mem_inter_iff, mem_preimage, mem_Iic, mem_Icc]
        have hinv_mem := channelInv_mem_Icc hs0 hs1 ha0 ha1.le
        constructor
        · rintro ⟨hle, hu0, hu1⟩
          refine ⟨hu0, ?_⟩
          by_contra hgt
          push Not at hgt
          have hlt := channelMap_strictMono hs0 hs1 hinv_mem ⟨hu0, hu1⟩ hgt
          rw [channelMap_channelInv hs0 hs1 ha0 ha1.le] at hlt
          linarith
        · rintro ⟨hu0, huinv⟩
          have hu1 : u ≤ 1 := le_trans huinv hinv_mem.2
          refine ⟨?_, hu0, hu1⟩
          rcases eq_or_lt_of_le huinv with rfl | hlt
          · rw [channelMap_channelInv hs0 hs1 ha0 ha1.le]
          · have hlt' := channelMap_strictMono hs0 hs1 ⟨hu0, hu1⟩ hinv_mem hlt
            rw [channelMap_channelInv hs0 hs1 ha0 ha1.le] at hlt'
            exact hlt'.le
      rw [unif01, Measure.restrict_apply (hmeas_g measurableSet_Iic), hpre,
        Real.volume_Icc, sub_zero]
      have hinter : Iic a ∩ Icc (0 : ℝ) 1 = Icc (0 : ℝ) a := by
        ext z
        simp only [mem_inter_iff, mem_Iic, mem_Icc]
        constructor
        · rintro ⟨h1, h2, _⟩; exact ⟨h2, h1⟩
        · rintro ⟨h1, h2⟩; exact ⟨h2, h1, le_trans h2 ha1.le⟩
      rw [Measure.restrict_restrict measurableSet_Iic, hinter]
      have hnn : ∀ z ∈ Icc (0 : ℝ) a, 0 ≤ channelDensity s z :=
        fun z hz => le_trans (by norm_num)
          (channelDensity_bounds hs0 hs1 hz.1 (le_trans hz.2 ha1.le)).1
      have hint : IntegrableOn (channelDensity s) (Icc (0 : ℝ) a) volume :=
        ((continuousOn_channelDensity hs0 hs1).mono (fun z hz => ⟨hz.1, le_trans hz.2 ha1.le⟩)).integrableOn_Icc
      rw [← ofReal_integral_eq_lintegral_ofReal hint
        ((ae_restrict_iff' measurableSet_Icc).mpr (Filter.Eventually.of_forall hnn))]
      have heq : ∫ z in Icc (0 : ℝ) a, channelDensity s z = ∫ z in (0 : ℝ)..a, channelDensity s z := by
        rw [intervalIntegral.integral_of_le ha0, MeasureTheory.integral_Icc_eq_integral_Ioc]
      rw [heq, integral_channelDensity_Icc hs0 hs1 ha0 ha1.le]

/-- Change of variables for the scalar channel: for any measurable `φ : ℝ → ℝ`,
`∫ u, φ (g_s u) ∂unif01 = ∫ z, φ z * p_s z ∂unif01`. -/
lemma integral_comp_channelMap {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    {φ : ℝ → ℝ} (hφ_meas : Measurable φ) :
    ∫ u, φ (channelMap s u) ∂unif01 = ∫ z, φ z * channelDensity s z ∂unif01 := by
  have hmeas_g : Measurable (channelMap s) := by unfold channelMap; fun_prop
  have hmeas_p : Measurable (channelDensity s) := by unfold channelDensity channelDisc; fun_prop
  have h_ae : AEStronglyMeasurable φ (Measure.map (channelMap s) unif01) :=
    hφ_meas.aestronglyMeasurable
  rw [← integral_map hmeas_g.aemeasurable h_ae, map_channelMap_unif01 hs0 hs1]
  have hnn : ∀ᵐ z ∂unif01, 0 ≤ channelDensity s z := by
    rw [unif01, ae_restrict_iff' measurableSet_Icc]
    exact Filter.Eventually.of_forall fun z hz =>
      le_trans (by norm_num) (channelDensity_bounds hs0 hs1 hz.1 hz.2).1
  rw [integral_withDensity_eq_integral_toReal_smul (hmeas_p.ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae ?_
  filter_upwards [hnn] with z hz
  rw [ENNReal.toReal_ofReal hz, smul_eq_mul, mul_comm]

/-- Derivative bound `|∂_s p_s(z)| ≤ 6` for `s ∈ [0, 1/2], z ∈ [0, 1]`. -/
lemma abs_deriv_channelDensity_le {s z : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    HasDerivAt (fun r => channelDensity r z)
      (-(1 + s - 2 * z) / (Real.sqrt (channelDisc s z)) ^ 3) s ∧
    |-(1 + s - 2 * z) / (Real.sqrt (channelDisc s z)) ^ 3| ≤ 6 := by
  have hd_pos : 0 < channelDisc s z := lt_of_lt_of_le (by norm_num) (channelDisc_pos hs0 hs1 hz0 hz1)
  have hw_pos : 0 < Real.sqrt (channelDisc s z) := Real.sqrt_pos.mpr hd_pos
  constructor
  · unfold channelDensity
    have hdisc : HasDerivAt (fun r => channelDisc r z) (2 * (1 + s) - 4 * z) s := by
      unfold channelDisc
      have h1 : HasDerivAt (fun r : ℝ => (1 + r) ^ 2) (2 * (1 + s) ^ (2 - 1) * (0 + 1)) s :=
        ((hasDerivAt_const s (1 : ℝ)).add (hasDerivAt_id s)).pow 2
      have h2 : HasDerivAt (fun r : ℝ => 4 * r * z) ((4 * 1) * z) s := by
        simpa using ((hasDerivAt_const s (4 : ℝ)).mul (hasDerivAt_id s)).mul_const z
      exact (h1.sub h2).congr_deriv (by ring)
    have hsqrt : HasDerivAt (fun r => Real.sqrt (channelDisc r z))
        (1 / (2 * Real.sqrt (channelDisc s z)) * (2 * (1 + s) - 4 * z)) s :=
      (Real.hasDerivAt_sqrt hd_pos.ne').comp s hdisc
    have hinv := hsqrt.inv hw_pos.ne'
    refine hinv.congr_deriv ?_
    field_simp [hw_pos.ne']
    ring
  · set u := channelInv s z
    have hu := channelInv_mem_Icc hs0 hs1 hz0 hz1
    have hzu : z = channelMap s u := (channelMap_channelInv hs0 hs1 hz0 hz1).symm
    have hw_eq : Real.sqrt (channelDisc s z) = 1 + s * (1 - 2 * u) := by
      rw [hzu, channelDisc_comp_channelMap]
      have h12u : -1 ≤ 1 - 2 * u := by linarith [hu.2]
      exact Real.sqrt_sq (by nlinarith)
    set w := Real.sqrt (channelDisc s z)
    have hw_lo : 1 / 2 ≤ w := (sqrt_channelDisc_bounds hs0 hs1 hz0 hz1).1
    have hnum_eq : 1 + s - 2 * z = (1 - 2 * u) * w + 2 * s * u * (1 - u) := by
      rw [hzu, hw_eq]
      unfold channelMap
      ring
    have habs_num : |1 + s - 2 * z| ≤ (3 / 2 : ℝ) * w := by
      rw [hnum_eq]
      have h1 : |(1 - 2 * u) * w| ≤ w := by
        rw [abs_mul, abs_of_pos hw_pos]
        have h12u : |1 - 2 * u| ≤ 1 := abs_le.mpr ⟨by linarith [hu.2], by linarith [hu.1]⟩
        nlinarith
      have h2 : |2 * s * u * (1 - u)| ≤ 1 / 4 := by
        have hu0 : 0 ≤ u := hu.1
        have h1u : 0 ≤ 1 - u := by linarith [hu.2]
        have hnn : 0 ≤ 2 * s * u * (1 - u) := mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hs0) hu0) h1u
        rw [abs_of_nonneg hnn]
        have hu14 : u * (1 - u) ≤ 1 / 4 := by nlinarith [sq_nonneg (u - 1 / 2)]
        nlinarith
      calc |(1 - 2 * u) * w + 2 * s * u * (1 - u)|
          ≤ |(1 - 2 * u) * w| + |2 * s * u * (1 - u)| := abs_add_le _ _
        _ ≤ w + 1 / 4 := by linarith
        _ ≤ (3 / 2 : ℝ) * w := by linarith
    rw [abs_div, abs_neg, abs_of_pos (pow_pos hw_pos 3)]
    rw [div_le_iff₀ (pow_pos hw_pos 3)]
    nlinarith [sq_nonneg w]

/-- Lipschitz bound `|p_s(z) - p_t(z)| ≤ 6 |s - t|` on `[0, 1/2] × [0, 1]`. -/
lemma abs_channelDensity_sub_le {s t z : ℝ}
    (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    |channelDensity s z - channelDensity t z| ≤ 6 * |s - t| := by
  have hconv : Convex ℝ (Icc (0 : ℝ) (1 / 2)) := convex_Icc _ _
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := fun r => channelDensity r z)
    (f' := fun r => -(1 + r - 2 * z) / (Real.sqrt (channelDisc r z)) ^ 3)
    (s := Icc (0 : ℝ) (1 / 2)) (C := 6)
    (fun r hr => (abs_deriv_channelDensity_le hr.1 hr.2 hz0 hz1).1.hasDerivWithinAt)
    (fun r hr => by
      have hb := (abs_deriv_channelDensity_le hr.1 hr.2 hz0 hz1).2
      rwa [Real.norm_eq_abs])
    hconv ⟨ht0, ht1⟩ ⟨hs0, hs1⟩
  simpa [Real.norm_eq_abs] using h

/-- Scalar channel KL divergence `D(ν_s || ν_t) = ∫_0^1 p_s(z) log(p_s(z) / p_t(z)) dz`. -/
noncomputable def channelKL (s t : ℝ) : ℝ :=
  ∫ z, channelDensity s z * Real.log (channelDensity s z / channelDensity t z) ∂unif01

/-- Lemma 8 (upper bound): `D(ν_s || ν_t) ≤ 54 (s - t)^2` for `s, t ∈ [0, 1/2]`. -/
lemma channelKL_le {s t : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) :
    channelKL s t ≤ 54 * (s - t) ^ 2 := by
  unfold channelKL
  have hpt_pos : ∀ z ∈ Icc (0 : ℝ) 1, 2 / 3 ≤ channelDensity t z :=
    fun z hz => (channelDensity_bounds ht0 ht1 hz.1 hz.2).1
  have hps_pos : ∀ z ∈ Icc (0 : ℝ) 1, 0 < channelDensity s z :=
    fun z hz => lt_of_lt_of_le (by norm_num) (channelDensity_bounds hs0 hs1 hz.1 hz.2).1
  have hpt_pos' : ∀ z ∈ Icc (0 : ℝ) 1, 0 < channelDensity t z :=
    fun z hz => lt_of_lt_of_le (by norm_num) (hpt_pos z hz)
  have hint_s : Integrable (channelDensity s) unif01 :=
    (continuousOn_channelDensity hs0 hs1).integrableOn_Icc
  have hint_t : Integrable (channelDensity t) unif01 :=
    (continuousOn_channelDensity ht0 ht1).integrableOn_Icc
  have hcont_kl : ContinuousOn
      (fun z => channelDensity s z * Real.log (channelDensity s z / channelDensity t z))
      (Icc (0 : ℝ) 1) := by
    apply ContinuousOn.mul (continuousOn_channelDensity hs0 hs1)
    apply ContinuousOn.log
    · exact (continuousOn_channelDensity hs0 hs1).div (continuousOn_channelDensity ht0 ht1)
        (fun z hz => (hpt_pos' z hz).ne')
    · intro z hz
      exact (div_pos (hps_pos z hz) (hpt_pos' z hz)).ne'
  have hint_kl : Integrable
      (fun z => channelDensity s z * Real.log (channelDensity s z / channelDensity t z)) unif01 :=
    hcont_kl.integrableOn_Icc
  have hint_diff_fun : Integrable (fun z => channelDensity s z - channelDensity t z) unif01 :=
    hint_s.sub hint_t
  have hint_rhs : Integrable
      (fun z => 54 * (s - t) ^ 2 + (channelDensity s z - channelDensity t z)) unif01 :=
    (integrable_const _).add hint_diff_fun
  have hptwise : ∀ᵐ z ∂unif01,
      channelDensity s z * Real.log (channelDensity s z / channelDensity t z) ≤
      54 * (s - t) ^ 2 + (channelDensity s z - channelDensity t z) := by
    rw [unif01, ae_restrict_iff' measurableSet_Icc]
    refine Filter.Eventually.of_forall fun z hz => ?_
    have hps := hps_pos z hz
    have hpt := hpt_pos z hz
    have hpt0 := hpt_pos' z hz
    have hlog := Real.log_le_sub_one_of_pos (div_pos hps hpt0)
    have h1 : channelDensity s z * Real.log (channelDensity s z / channelDensity t z) ≤
        (channelDensity s z - channelDensity t z) ^ 2 / channelDensity t z +
        (channelDensity s z - channelDensity t z) := by
      have hid : channelDensity s z * (channelDensity s z / channelDensity t z - 1) =
          (channelDensity s z - channelDensity t z) ^ 2 / channelDensity t z +
          (channelDensity s z - channelDensity t z) := by
        field_simp [hpt0.ne']
        ring
      rw [← hid]
      exact mul_le_mul_of_nonneg_left hlog hps.le
    have hlip := abs_channelDensity_sub_le hs0 hs1 ht0 ht1 hz.1 hz.2
    have hsq : (channelDensity s z - channelDensity t z) ^ 2 ≤ 36 * (s - t) ^ 2 := by
      calc (channelDensity s z - channelDensity t z) ^ 2
          = |channelDensity s z - channelDensity t z| ^ 2 := (sq_abs _).symm
        _ ≤ (6 * |s - t|) ^ 2 := by
            nlinarith [abs_nonneg (channelDensity s z - channelDensity t z), abs_nonneg (s - t)]
        _ = 36 * (s - t) ^ 2 := by rw [mul_pow, sq_abs]; ring
    have h2 : (channelDensity s z - channelDensity t z) ^ 2 / channelDensity t z ≤
        54 * (s - t) ^ 2 := by
      rw [div_le_iff₀ hpt0]
      nlinarith [sq_nonneg (s - t)]
    linarith
  have hmono := integral_mono_ae hint_kl hint_rhs hptwise
  have hint_diff : ∫ z, (channelDensity s z - channelDensity t z) ∂unif01 = 0 := by
    rw [integral_sub hint_s hint_t]
    have hs_one : ∫ z, channelDensity s z ∂unif01 = 1 := by
      rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
        ← intervalIntegral.integral_of_le zero_le_one, integral_channelDensity_one hs0 hs1]
    have ht_one : ∫ z, channelDensity t z ∂unif01 = 1 := by
      rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
        ← intervalIntegral.integral_of_le zero_le_one, integral_channelDensity_one ht0 ht1]
    linarith
  calc ∫ z, channelDensity s z * Real.log (channelDensity s z / channelDensity t z) ∂unif01
      ≤ ∫ z, (54 * (s - t) ^ 2 + (channelDensity s z - channelDensity t z)) ∂unif01 := hmono
    _ = (∫ _ : ℝ, 54 * (s - t) ^ 2 ∂unif01) +
        ∫ z, (channelDensity s z - channelDensity t z) ∂unif01 :=
        integral_add (integrable_const _) hint_diff_fun
    _ = 54 * (s - t) ^ 2 := by simp [hint_diff]

/-- Integral `∫_0^1 u (1 - u) du = 1/6`. -/
lemma integral_mul_one_sub_unif01 :
    ∫ u : ℝ, u * (1 - u) ∂unif01 = 1 / 6 := by
  rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le zero_le_one]
  have hderiv : ∀ x ∈ uIcc (0 : ℝ) 1,
      HasDerivAt (fun u : ℝ => u ^ 2 / 2 - u ^ 3 / 3) (x * (1 - x)) x := by
    intro x _
    have h1 : HasDerivAt (fun u : ℝ => u ^ 2 / 2) (2 * x ^ (2 - 1) / 2) x :=
      (hasDerivAt_pow 2 x).div_const 2
    have h2 : HasDerivAt (fun u : ℝ => u ^ 3 / 3) (3 * x ^ (3 - 1) / 3) x :=
      (hasDerivAt_pow 3 x).div_const 3
    exact (h1.sub h2).congr_deriv (by ring)
  have hint : IntervalIntegrable (fun u : ℝ => u * (1 - u)) volume 0 1 := by
    apply Continuous.intervalIntegrable
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
  norm_num

end ScalarChannel

section DivergenceInequalities

/-- Binary KL divergence lower bound: for `r, s ∈ (0, 1)`,
`2 (r - s)^2 ≤ r log(r/s) + (1 - r) log((1 - r)/(1 - s))`. -/
lemma binary_pinsker {r s : ℝ} (hr0 : 0 < r) (hr1 : r < 1) (hs0 : 0 < s) (hs1 : s < 1) :
    2 * (r - s) ^ 2 ≤ r * Real.log (r / s) + (1 - r) * Real.log ((1 - r) / (1 - s)) := by
  let g : ℝ → ℝ := fun x =>
    x * Real.log (x / s) + (1 - x) * Real.log ((1 - x) / (1 - s)) - 2 * (x - s) ^ 2
  let g' : ℝ → ℝ := fun x =>
    Real.log (x / s) - Real.log ((1 - x) / (1 - s)) - 4 * (x - s)
  let g'' : ℝ → ℝ := fun x => 1 / x + 1 / (1 - x) - 4
  have h1y_deriv : ∀ x : ℝ, HasDerivAt (fun y : ℝ => 1 - y) (-1) x := fun x => by
    have h := (hasDerivAt_id x).const_sub (1 : ℝ)
    exact h
  have hg_deriv : ∀ x ∈ Ioo (0 : ℝ) 1, HasDerivAt g (g' x) x := by
    intro x hx
    have h1x : 0 < 1 - x := by linarith [hx.2]
    have h1s : 0 < 1 - s := by linarith
    have ha : HasDerivAt (fun y => y * Real.log (y / s))
        (1 * Real.log (x / s) + x * ((1 / s) / (x / s))) x :=
      (hasDerivAt_id x).mul (((hasDerivAt_id x).div_const s).log (div_pos hx.1 hs0).ne')
    have hb : HasDerivAt (fun y => (1 - y) * Real.log ((1 - y) / (1 - s)))
        ((-1) * Real.log ((1 - x) / (1 - s)) +
          (1 - x) * (((-1) / (1 - s)) / ((1 - x) / (1 - s)))) x :=
      (h1y_deriv x).mul (((h1y_deriv x).div_const (1 - s)).log (div_pos h1x h1s).ne')
    have hc : HasDerivAt (fun y => 2 * (y - s) ^ 2) (2 * (2 * (x - s) ^ (2 - 1) * 1)) x :=
      (((hasDerivAt_id x).sub_const s).pow 2).const_mul 2
    refine ((ha.add hb).sub hc).congr_deriv ?_
    dsimp [g']
    field_simp [hx.1.ne', h1x.ne', hs0.ne', h1s.ne']
    ring
  have hg'_deriv : ∀ x ∈ Ioo (0 : ℝ) 1, HasDerivAt g' (g'' x) x := by
    intro x hx
    have h1x : 0 < 1 - x := by linarith [hx.2]
    have h1s : 0 < 1 - s := by linarith
    have ha : HasDerivAt (fun y => Real.log (y / s)) ((1 / s) / (x / s)) x :=
      ((hasDerivAt_id x).div_const s).log (div_pos hx.1 hs0).ne'
    have hb : HasDerivAt (fun y => Real.log ((1 - y) / (1 - s)))
        (((-1) / (1 - s)) / ((1 - x) / (1 - s))) x :=
      ((h1y_deriv x).div_const (1 - s)).log (div_pos h1x h1s).ne'
    have hc : HasDerivAt (fun y => 4 * (y - s)) (4 * 1) x :=
      ((hasDerivAt_id x).sub_const s).const_mul 4
    refine ((ha.sub hb).sub hc).congr_deriv ?_
    dsimp [g'']
    field_simp [hx.1.ne', h1x.ne', hs0.ne', h1s.ne']
    ring
  have hg''_nonneg : ∀ x ∈ Ioo (0 : ℝ) 1, 0 ≤ g'' x := by
    intro x hx
    dsimp [g'']
    have h1x : 0 < 1 - x := by linarith [hx.2]
    have hcalc : 1 / x + 1 / (1 - x) - 4 = (1 - 2 * x) ^ 2 / (x * (1 - x)) := by
      field_simp [hx.1.ne', h1x.ne']
      ring
    rw [hcalc]
    exact div_nonneg (sq_nonneg _) (mul_nonneg hx.1.le h1x.le)
  have hg'_mono : MonotoneOn g' (Ioo (0 : ℝ) 1) :=
    monotoneOn_of_deriv_nonneg (convex_Ioo 0 1)
      (fun x hx => (hg'_deriv x hx).continuousAt.continuousWithinAt)
      (fun x hx => by
        rw [interior_Ioo] at hx
        exact (hg'_deriv x hx).differentiableAt.differentiableWithinAt)
      (fun x hx => by
        rw [interior_Ioo] at hx
        rw [(hg'_deriv x hx).deriv]
        exact hg''_nonneg x hx)
  have hgs : g s = 0 := by
    dsimp [g]
    have h1s : 1 - s ≠ 0 := by linarith
    simp [div_self hs0.ne', div_self h1s]
  have hg's : g' s = 0 := by
    dsimp [g']
    have h1s : 1 - s ≠ 0 := by linarith
    simp [div_self hs0.ne', div_self h1s]
  have hgr_nonneg : 0 ≤ g r := by
    rcases lt_trichotomy r s with hlt | rfl | hgt
    · have hcont : ContinuousOn g (Icc r s) := fun x hx =>
        (hg_deriv x ⟨lt_of_lt_of_le hr0 hx.1, lt_of_le_of_lt hx.2 hs1⟩).continuousAt.continuousWithinAt
      have hdiff : ∀ x ∈ Ioo r s, HasDerivAt g (g' x) x := fun x hx =>
        hg_deriv x ⟨lt_trans hr0 hx.1, lt_trans hx.2 hs1⟩
      obtain ⟨c, hc, hcmvt⟩ := exists_hasDerivAt_eq_slope g g' hlt hcont hdiff
      have hgle : g' c ≤ g' s := hg'_mono ⟨lt_trans hr0 hc.1, lt_trans hc.2 hs1⟩ ⟨hs0, hs1⟩ hc.2.le
      rw [hg's] at hgle
      rw [hgs, zero_sub] at hcmvt
      have hneg : -g r / (s - r) ≤ 0 := by linarith
      have hsr : 0 < s - r := by linarith
      have hneg' : -g r ≤ 0 := (div_nonpos_iff.mp hneg).elim (fun h => by linarith) (fun h => h.1)
      linarith
    · rw [hgs]
    · have hcont : ContinuousOn g (Icc s r) := fun x hx =>
        (hg_deriv x ⟨lt_of_lt_of_le hs0 hx.1, lt_of_le_of_lt hx.2 hr1⟩).continuousAt.continuousWithinAt
      have hdiff : ∀ x ∈ Ioo s r, HasDerivAt g (g' x) x := fun x hx =>
        hg_deriv x ⟨lt_trans hs0 hx.1, lt_trans hx.2 hr1⟩
      obtain ⟨c, hc, hcmvt⟩ := exists_hasDerivAt_eq_slope g g' hgt hcont hdiff
      have hge : g' s ≤ g' c := hg'_mono ⟨hs0, hs1⟩ ⟨lt_trans hs0 hc.1, lt_trans hc.2 hr1⟩ hc.1.le
      rw [hg's] at hge
      rw [hgs, sub_zero] at hcmvt
      have hpos : 0 ≤ g r / (r - s) := by linarith
      have hrs : 0 < r - s := by linarith
      exact (div_nonneg_iff.mp hpos).elim (fun h => h.1) (fun h => by linarith)
  dsimp [g] at hgr_nonneg
  linarith

/-- Pointwise log-sum inequality on a measurable set `A`: for positive integrable densities
`p, q` with `∫_A p = r > 0` and `∫_A q = s > 0`, `r log(r/s) ≤ ∫_A p log(p/q)`. -/
lemma log_sum_set_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {p q : Ω → ℝ} {A : Set Ω}
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_int : IntegrableOn p A μ) (hq_int : IntegrableOn q A μ)
    (hkl_int : IntegrableOn (fun ω => p ω * Real.log (p ω / q ω)) A μ)
    (hr_pos : 0 < ∫ ω in A, p ω ∂μ) (hs_pos : 0 < ∫ ω in A, q ω ∂μ) :
    (∫ ω in A, p ω ∂μ) * Real.log ((∫ ω in A, p ω ∂μ) / (∫ ω in A, q ω ∂μ)) ≤
      ∫ ω in A, p ω * Real.log (p ω / q ω) ∂μ := by
  set r := ∫ ω in A, p ω ∂μ
  set s := ∫ ω in A, q ω ∂μ
  have hpt : ∀ ω, p ω * Real.log (r / s) + p ω - (r / s) * q ω ≤
      p ω * Real.log (p ω / q ω) := by
    intro ω
    have hp := hp_pos ω
    have hq := hq_pos ω
    have hz : 0 < (r / s) * (q ω / p ω) := by positivity
    have hlog := Real.log_le_sub_one_of_pos hz
    have hlog_eq : Real.log ((r / s) * (q ω / p ω)) =
        Real.log (r / s) - Real.log (p ω / q ω) := by
      rw [Real.log_mul (div_pos hr_pos hs_pos).ne' (div_pos hq hp).ne',
        Real.log_div hq.ne' hp.ne', Real.log_div hp.ne' hq.ne']
      ring
    rw [hlog_eq] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog hp.le
    have hid : p ω * ((r / s) * (q ω / p ω) - 1) = (r / s) * q ω - p ω := by
      field_simp [hp.ne']
    rw [hid] at hmul
    linarith
  have h1 : IntegrableOn (fun ω => p ω * Real.log (r / s)) A μ := hp_int.mul_const _
  have h2 : IntegrableOn (fun ω => p ω * Real.log (r / s) + p ω) A μ := h1.add hp_int
  have h3 : IntegrableOn (fun ω => (r / s) * q ω) A μ := hq_int.const_mul _
  have hint_lhs : IntegrableOn (fun ω => p ω * Real.log (r / s) + p ω - (r / s) * q ω) A μ :=
    h2.sub h3
  have hmono := setIntegral_mono hint_lhs hkl_int hpt
  have hlhs_eq : ∫ ω in A, (p ω * Real.log (r / s) + p ω - (r / s) * q ω) ∂μ =
      r * Real.log (r / s) := by
    rw [integral_sub h2 h3, integral_add h1 hp_int, integral_mul_const, integral_const_mul]
    change r * Real.log (r / s) + r - (r / s) * s = r * Real.log (r / s)
    field_simp [hs_pos.ne']
    ring
  linarith

/-- General Pinsker inequality (Eq. (16)): for everywhere-positive probability densities `p, q`
w.r.t. `μ` and any measurable `V` with `0 ≤ V ≤ b`,
`|∫ V p - ∫ V q| ≤ b * √((∫ p log(p/q)) / 2)`. -/
lemma pinsker_density {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {p q V : Ω → ℝ} {b : ℝ} (hb : 0 ≤ b)
    (hp_meas : Measurable p) (hq_meas : Measurable q)
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_int : Integrable p μ) (hq_int : Integrable q μ)
    (hp_one : ∫ ω, p ω ∂μ = 1) (hq_one : ∫ ω, q ω ∂μ = 1)
    (hkl_int : Integrable (fun ω => p ω * Real.log (p ω / q ω)) μ)
    (hV_meas : Measurable V) (hV_bounds : ∀ ω, 0 ≤ V ω ∧ V ω ≤ b) :
    |∫ ω, V ω * p ω ∂μ - ∫ ω, V ω * q ω ∂μ| ≤
      b * Real.sqrt ((∫ ω, p ω * Real.log (p ω / q ω) ∂μ) / 2) := by
  let A : Set Ω := {ω | q ω ≤ p ω}
  have hA : MeasurableSet A := measurableSet_le hq_meas hp_meas
  set r := ∫ ω in A, p ω ∂μ
  set s := ∫ ω in A, q ω ∂μ
  have hkl_nonneg : 0 ≤ ∫ ω, p ω * Real.log (p ω / q ω) ∂μ := by
    have hpt : ∀ ω, p ω - q ω ≤ p ω * Real.log (p ω / q ω) := by
      intro ω
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hq_pos ω) (hp_pos ω))
      rw [Real.log_div (hq_pos ω).ne' (hp_pos ω).ne'] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (hp_pos ω).le
      have hid : p ω * (q ω / p ω - 1) = q ω - p ω := by field_simp [(hp_pos ω).ne']
      rw [hid] at hmul
      rw [Real.log_div (hp_pos ω).ne' (hq_pos ω).ne']
      linarith
    have hsub_int : Integrable (fun ω => p ω - q ω) μ := hp_int.sub hq_int
    have hmono := integral_mono hsub_int hkl_int hpt
    have hsub_eq : ∫ ω, (p ω - q ω) ∂μ = 0 := by
      rw [integral_sub hp_int hq_int, hp_one, hq_one, sub_self]
    linarith
  have hVp_int : Integrable (fun ω => V ω * p ω) μ :=
    Integrable.mono' (hp_int.const_mul b) (hV_meas.mul hp_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hV_bounds ω).1, abs_of_pos (hp_pos ω)]
        exact mul_le_mul_of_nonneg_right (hV_bounds ω).2 (hp_pos ω).le)
  have hVq_int : Integrable (fun ω => V ω * q ω) μ :=
    Integrable.mono' (hq_int.const_mul b) (hV_meas.mul hq_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hV_bounds ω).1, abs_of_pos (hq_pos ω)]
        exact mul_le_mul_of_nonneg_right (hV_bounds ω).2 (hq_pos ω).le)
  have hdiff_split : ∫ ω, V ω * p ω ∂μ - ∫ ω, V ω * q ω ∂μ =
      (∫ ω in A, V ω * (p ω - q ω) ∂μ) + (∫ ω in Aᶜ, V ω * (p ω - q ω) ∂μ) := by
    rw [← integral_sub hVp_int hVq_int]
    have heq : (fun ω => V ω * p ω - V ω * q ω) = fun ω => V ω * (p ω - q ω) := by
      funext ω; ring
    rw [heq, ← integral_add_compl hA (by rw [← heq]; exact hVp_int.sub hVq_int)]
  have hcomp_p : ∫ ω in Aᶜ, p ω ∂μ = 1 - r := by
    have h := integral_add_compl hA hp_int
    linarith
  have hcomp_q : ∫ ω in Aᶜ, q ω ∂μ = 1 - s := by
    have h := integral_add_compl hA hq_int
    linarith
  have hpos_int : ∫ ω in A, (p ω - q ω) ∂μ = r - s :=
    integral_sub hp_int.integrableOn hq_int.integrableOn
  have hneg_int : ∫ ω in Aᶜ, (p ω - q ω) ∂μ = -(r - s) := by
    rw [integral_sub hp_int.integrableOn hq_int.integrableOn, hcomp_p, hcomp_q]; ring
  have hA_bounds : 0 ≤ ∫ ω in A, V ω * (p ω - q ω) ∂μ ∧
      ∫ ω in A, V ω * (p ω - q ω) ∂μ ≤ b * (r - s) := by
    have hint1 : IntegrableOn (fun ω => V ω * (p ω - q ω)) A μ := by
      have heq : (fun ω => V ω * (p ω - q ω)) = fun ω => V ω * p ω - V ω * q ω := by
        funext ω; ring
      rw [heq]; exact (hVp_int.sub hVq_int).integrableOn
    constructor
    · exact setIntegral_nonneg hA fun ω hω => mul_nonneg (hV_bounds ω).1 (sub_nonneg.mpr hω)
    · calc ∫ ω in A, V ω * (p ω - q ω) ∂μ
          ≤ ∫ ω in A, b * (p ω - q ω) ∂μ :=
            setIntegral_mono_on hint1 ((hp_int.sub hq_int).const_mul b).integrableOn hA
              fun ω hω => mul_le_mul_of_nonneg_right (hV_bounds ω).2 (sub_nonneg.mpr hω)
        _ = b * (r - s) := by rw [integral_const_mul, hpos_int]
  have hAc_bounds : -(b * (r - s)) ≤ ∫ ω in Aᶜ, V ω * (p ω - q ω) ∂μ ∧
      ∫ ω in Aᶜ, V ω * (p ω - q ω) ∂μ ≤ 0 := by
    have hint2 : IntegrableOn (fun ω => V ω * (p ω - q ω)) Aᶜ μ := by
      have heq : (fun ω => V ω * (p ω - q ω)) = fun ω => V ω * p ω - V ω * q ω := by
        funext ω; ring
      rw [heq]; exact (hVp_int.sub hVq_int).integrableOn
    constructor
    · calc -(b * (r - s)) = ∫ ω in Aᶜ, b * (p ω - q ω) ∂μ := by
            rw [integral_const_mul, hneg_int]; ring
        _ ≤ ∫ ω in Aᶜ, V ω * (p ω - q ω) ∂μ :=
            setIntegral_mono_on ((hp_int.sub hq_int).const_mul b).integrableOn hint2 hA.compl
              fun ω hω => by
                have hlt : p ω < q ω := not_le.mp hω
                have hdiff_le : p ω - q ω ≤ 0 := by linarith
                nlinarith [(hV_bounds ω).2]
    · exact setIntegral_nonpos hA.compl fun ω hω => by
        have hlt : p ω < q ω := not_le.mp hω
        exact mul_nonpos_of_nonneg_of_nonpos (hV_bounds ω).1 (by linarith)
  have htv_bound : |∫ ω, V ω * p ω ∂μ - ∫ ω, V ω * q ω ∂μ| ≤ b * (r - s) := by
    rw [hdiff_split, abs_le]
    constructor <;> linarith
  have hkl_ge : 2 * (r - s) ^ 2 ≤ ∫ ω, p ω * Real.log (p ω / q ω) ∂μ := by
    have hr0 : 0 ≤ r := setIntegral_nonneg hA fun ω _ => (hp_pos ω).le
    have hs0 : 0 ≤ s := setIntegral_nonneg hA fun ω _ => (hq_pos ω).le
    have hr1 : r ≤ 1 := by
      have : 0 ≤ 1 - r := by rw [← hcomp_p]; exact setIntegral_nonneg hA.compl fun ω _ => (hp_pos ω).le
      linarith
    have hs1 : s ≤ 1 := by
      have : 0 ≤ 1 - s := by rw [← hcomp_q]; exact setIntegral_nonneg hA.compl fun ω _ => (hq_pos ω).le
      linarith
    have hrs : s ≤ r := by
      have : 0 ≤ r - s := by rw [← hpos_int]; exact setIntegral_nonneg hA fun ω hω => sub_nonneg.mpr hω
      linarith
    by_cases heq_rs : r = s
    · rw [heq_rs, sub_self, sq, mul_zero, mul_zero]; exact hkl_nonneg
    · have hlt_sr : s < r := lt_of_le_of_ne hrs (Ne.symm heq_rs)
      have hμA_ne : μ A ≠ 0 := by
        intro h0
        have hr0' : r = 0 := by dsimp [r]; rw [Measure.restrict_eq_zero.mpr h0, integral_zero_measure]
        have hs0' : s = 0 := by dsimp [s]; rw [Measure.restrict_eq_zero.mpr h0, integral_zero_measure]
        linarith
      have hμAc_ne : μ Aᶜ ≠ 0 := by
        intro h0
        have hr1' : 1 - r = 0 := by
          rw [← hcomp_p, Measure.restrict_eq_zero.mpr h0, integral_zero_measure]
        have hs1' : 1 - s = 0 := by
          rw [← hcomp_q, Measure.restrict_eq_zero.mpr h0, integral_zero_measure]
        linarith
      have hpos_int_of_ne : ∀ (f : Ω → ℝ) (S : Set Ω),
          (∀ ω, 0 < f ω) → IntegrableOn f S μ → μ S ≠ 0 → 0 < ∫ ω in S, f ω ∂μ := by
        intro f S hf_pos hf_int hS_ne
        have hnn : 0 ≤ ∫ ω in S, f ω ∂μ :=
          setIntegral_nonneg_of_ae (Filter.Eventually.of_forall fun ω => (hf_pos ω).le)
        refine lt_of_le_of_ne hnn (Ne.symm fun hzero => ?_)
        have hae0 := (integral_eq_zero_iff_of_nonneg (fun ω => (hf_pos ω).le) hf_int).mp hzero
        have hfalse : ∀ᵐ ω ∂(μ.restrict S), False := by
          filter_upwards [hae0] with ω hω
          exact (hf_pos ω).ne' hω
        have hzeroS : μ.restrict S = 0 := by
          rw [← Measure.measure_univ_eq_zero]
          have hmem : (univ : Set Ω) = {ω : Ω | ¬False} := by ext; simp
          rw [hmem]
          exact ae_iff.mp hfalse
        exact hS_ne (Measure.restrict_eq_zero.mp hzeroS)
      have hr_pos : 0 < r := hpos_int_of_ne p A hp_pos hp_int.integrableOn hμA_ne
      have hs_pos : 0 < s := hpos_int_of_ne q A hq_pos hq_int.integrableOn hμA_ne
      have h1r_pos : 0 < 1 - r := by
        rw [← hcomp_p]; exact hpos_int_of_ne p Aᶜ hp_pos hp_int.integrableOn hμAc_ne
      have h1s_pos : 0 < 1 - s := by
        rw [← hcomp_q]; exact hpos_int_of_ne q Aᶜ hq_pos hq_int.integrableOn hμAc_ne
      have h1 := log_sum_set_integral hp_pos hq_pos hp_int.integrableOn hq_int.integrableOn
        hkl_int.integrableOn hr_pos hs_pos
      have h2 := log_sum_set_integral hp_pos hq_pos hp_int.integrableOn hq_int.integrableOn
        hkl_int.integrableOn (by rwa [hcomp_p]) (by rwa [hcomp_q])
      rw [hcomp_p, hcomp_q] at h2
      have hsum := integral_add_compl hA hkl_int
      have hbp := binary_pinsker hr_pos (by linarith) hs_pos (by linarith)
      linarith
  have hle_sqrt : r - s ≤ Real.sqrt ((∫ ω, p ω * Real.log (p ω / q ω) ∂μ) / 2) := by
    have hrs : 0 ≤ r - s := by
      rw [← hpos_int]; exact setIntegral_nonneg hA fun ω hω => sub_nonneg.mpr hω
    calc r - s = Real.sqrt ((r - s) ^ 2) := (Real.sqrt_sq hrs).symm
      _ ≤ Real.sqrt ((∫ ω, p ω * Real.log (p ω / q ω) ∂μ) / 2) :=
          Real.sqrt_le_sqrt (by linarith)
  exact le_trans htv_bound (mul_le_mul_of_nonneg_left hle_sqrt hb)

/-- General second-moment Hellinger-KL estimate (Eq. (23)):
`|∫ V p - ∫ V q| ≤ √(2 (∫ V^2 p + ∫ V^2 q)) * √(∫ p log(p/q))`. -/
lemma hellinger_kl_density {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {p q V : Ω → ℝ}
    (hp_meas : Measurable p) (hq_meas : Measurable q) (hV_meas : Measurable V)
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_int : Integrable p μ) (hq_int : Integrable q μ)
    (hp_one : ∫ ω, p ω ∂μ = 1) (hq_one : ∫ ω, q ω ∂μ = 1)
    (hkl_int : Integrable (fun ω => p ω * Real.log (p ω / q ω)) μ)
    (hV2p_int : Integrable (fun ω => V ω ^ 2 * p ω) μ)
    (hV2q_int : Integrable (fun ω => V ω ^ 2 * q ω) μ)
    (hVp_int : Integrable (fun ω => V ω * p ω) μ)
    (hVq_int : Integrable (fun ω => V ω * q ω) μ) :
    |∫ ω, V ω * p ω ∂μ - ∫ ω, V ω * q ω ∂μ| ≤
      Real.sqrt (2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ)) *
      Real.sqrt (∫ ω, p ω * Real.log (p ω / q ω) ∂μ) := by
  let A : Ω → ℝ := fun ω => V ω * (Real.sqrt (p ω) + Real.sqrt (q ω))
  let B : Ω → ℝ := fun ω => Real.sqrt (p ω) - Real.sqrt (q ω)
  have hA2_le : ∀ ω, A ω ^ 2 ≤ 2 * (V ω ^ 2 * p ω + V ω ^ 2 * q ω) := by
    intro ω
    dsimp [A]
    have hsp := Real.sq_sqrt (hp_pos ω).le
    have hsq := Real.sq_sqrt (hq_pos ω).le
    nlinarith [sq_nonneg (V ω * (Real.sqrt (p ω) - Real.sqrt (q ω)))]
  have hB2_le : ∀ ω, B ω ^ 2 ≤ 2 * (p ω + q ω) := by
    intro ω
    dsimp [B]
    have hsp := Real.sq_sqrt (hp_pos ω).le
    have hsq := Real.sq_sqrt (hq_pos ω).le
    nlinarith [sq_nonneg (Real.sqrt (p ω) + Real.sqrt (q ω))]
  have hA2_int : Integrable (fun ω => A ω ^ 2) μ := by
    refine Integrable.mono' ((hV2p_int.add hV2q_int).const_mul 2)
      ((hV_meas.mul (hp_meas.sqrt.add hq_meas.sqrt)).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact hA2_le ω
  have hB2_int : Integrable (fun ω => B ω ^ 2) μ := by
    refine Integrable.mono' ((hp_int.add hq_int).const_mul 2)
      ((hp_meas.sqrt.sub hq_meas.sqrt).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact hB2_le ω
  have hAB_eq : (fun ω => A ω * B ω) = fun ω => V ω * p ω - V ω * q ω := by
    funext ω
    dsimp [A, B]
    have hsp := Real.sq_sqrt (hp_pos ω).le
    have hsq := Real.sq_sqrt (hq_pos ω).le
    have : (Real.sqrt (p ω) + Real.sqrt (q ω)) * (Real.sqrt (p ω) - Real.sqrt (q ω)) =
        p ω - q ω := by nlinarith
    calc V ω * (Real.sqrt (p ω) + Real.sqrt (q ω)) * (Real.sqrt (p ω) - Real.sqrt (q ω))
        = V ω * ((Real.sqrt (p ω) + Real.sqrt (q ω)) * (Real.sqrt (p ω) - Real.sqrt (q ω))) := by ring
      _ = V ω * (p ω - q ω) := by rw [this]
      _ = V ω * p ω - V ω * q ω := by ring
  have hAB_int : Integrable (fun ω => A ω * B ω) μ := by
    rw [hAB_eq]; exact hVp_int.sub hVq_int
  have hcs : (∫ ω, A ω * B ω ∂μ) ^ 2 ≤ (∫ ω, A ω ^ 2 ∂μ) * (∫ ω, B ω ^ 2 ∂μ) := by
    have hquad : ∀ t : ℝ, 0 ≤ t ^ 2 * (∫ ω, A ω ^ 2 ∂μ) - 2 * t * (∫ ω, A ω * B ω ∂μ) +
        (∫ ω, B ω ^ 2 ∂μ) := by
      intro t
      have h0 : 0 ≤ ∫ ω, (t * A ω - B ω) ^ 2 ∂μ := integral_nonneg fun ω => sq_nonneg _
      have hexp : (fun ω => (t * A ω - B ω) ^ 2) =
          fun ω => (t ^ 2 * A ω ^ 2 - 2 * t * (A ω * B ω)) + B ω ^ 2 := by
        funext ω; ring
      have ht1 : Integrable (fun ω => t ^ 2 * A ω ^ 2) μ := hA2_int.const_mul _
      have ht2 : Integrable (fun ω => 2 * t * (A ω * B ω)) μ := hAB_int.const_mul _
      have ht12 : Integrable (fun ω => t ^ 2 * A ω ^ 2 - 2 * t * (A ω * B ω)) μ := ht1.sub ht2
      rw [hexp, integral_add ht12 hB2_int, integral_sub ht1 ht2,
        integral_const_mul, integral_const_mul] at h0
      exact h0
    set a := ∫ ω, A ω ^ 2 ∂μ
    set b := ∫ ω, A ω * B ω ∂μ
    set c := ∫ ω, B ω ^ 2 ∂μ
    have ha0 : 0 ≤ a := integral_nonneg fun ω => sq_nonneg _
    by_cases ha : a = 0
    · have hlin : ∀ t : ℝ, 0 ≤ -2 * t * b + c := fun t => by simpa [ha] using hquad t
      have hb0 : b = 0 := by
        by_contra hb
        have h := hlin ((c + 1) / (2 * b))
        have hcalc : -2 * ((c + 1) / (2 * b)) * b + c = -1 := by field_simp [hb]; ring
        linarith
      simp [hb0, ha]
    · have hapos : 0 < a := lt_of_le_of_ne ha0 (Ne.symm ha)
      have h := hquad (b / a)
      have hcalc : (b / a) ^ 2 * a - 2 * (b / a) * b + c = (a * c - b ^ 2) / a := by
        field_simp [hapos.ne']; ring
      rw [hcalc] at h
      have hnum : 0 ≤ a * c - b ^ 2 := (div_nonneg_iff.mp h).elim (fun x => x.1) (fun x => by linarith)
      linarith
  have hA_bound : ∫ ω, A ω ^ 2 ∂μ ≤ 2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ) := by
    calc ∫ ω, A ω ^ 2 ∂μ
        ≤ ∫ ω, 2 * (V ω ^ 2 * p ω + V ω ^ 2 * q ω) ∂μ :=
          integral_mono hA2_int ((hV2p_int.add hV2q_int).const_mul 2) hA2_le
      _ = 2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ) := by
          rw [integral_const_mul, integral_add hV2p_int hV2q_int]
  have hB_bound : ∫ ω, B ω ^ 2 ∂μ ≤ ∫ ω, p ω * Real.log (p ω / q ω) ∂μ := by
    have hpt : ∀ ω, B ω ^ 2 ≤ p ω * Real.log (p ω / q ω) + (q ω - p ω) := by
      intro ω
      have hp := hp_pos ω
      have hq := hq_pos ω
      have hz : 0 < Real.sqrt (q ω / p ω) := Real.sqrt_pos.mpr (div_pos hq hp)
      have hlog := Real.log_le_sub_one_of_pos hz
      rw [Real.log_sqrt (div_pos hq hp).le, Real.log_div hq.ne' hp.ne'] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (by linarith : 0 ≤ 2 * p ω)
      have hsqrt_id : p ω * Real.sqrt (q ω / p ω) = Real.sqrt (p ω) * Real.sqrt (q ω) := by
        rw [Real.sqrt_div hq.le]
        have hsp := Real.sq_sqrt hp.le
        have hsp_ne : Real.sqrt (p ω) ≠ 0 := (Real.sqrt_pos.mpr hp).ne'
        field_simp [hsp_ne]
        nlinarith
      have hsp := Real.sq_sqrt hp.le
      have hsq := Real.sq_sqrt hq.le
      dsimp [B]
      rw [Real.log_div hp.ne' hq.ne']
      nlinarith
    have hqp_int : Integrable (fun ω => q ω - p ω) μ := hq_int.sub hp_int
    have hsum_int : Integrable (fun ω => p ω * Real.log (p ω / q ω) + (q ω - p ω)) μ :=
      hkl_int.add hqp_int
    have hmono := integral_mono hB2_int hsum_int hpt
    have hsum_eq : ∫ ω, (p ω * Real.log (p ω / q ω) + (q ω - p ω)) ∂μ =
        ∫ ω, p ω * Real.log (p ω / q ω) ∂μ := by
      rw [integral_add hkl_int hqp_int, integral_sub hq_int hp_int, hq_one, hp_one, sub_self, add_zero]
    linarith
  have h2_nn : 0 ≤ 2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ) :=
    le_trans (integral_nonneg fun ω => sq_nonneg _) hA_bound
  have hdiff_eq : ∫ ω, V ω * p ω ∂μ - ∫ ω, V ω * q ω ∂μ = ∫ ω, A ω * B ω ∂μ := by
    rw [← integral_sub hVp_int hVq_int, hAB_eq]
  rw [hdiff_eq]
  have hsq_le : (∫ ω, A ω * B ω ∂μ) ^ 2 ≤
      (2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ)) *
      (∫ ω, p ω * Real.log (p ω / q ω) ∂μ) :=
    le_trans hcs (mul_le_mul hA_bound hB_bound (integral_nonneg fun _ => sq_nonneg _) h2_nn)
  calc |∫ ω, A ω * B ω ∂μ|
      = Real.sqrt ((∫ ω, A ω * B ω ∂μ) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt ((2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ)) *
        (∫ ω, p ω * Real.log (p ω / q ω) ∂μ)) := Real.sqrt_le_sqrt hsq_le
    _ = Real.sqrt (2 * (∫ ω, V ω ^ 2 * p ω ∂μ + ∫ ω, V ω ^ 2 * q ω ∂μ)) *
        Real.sqrt (∫ ω, p ω * Real.log (p ω / q ω) ∂μ) := Real.sqrt_mul h2_nn _

end DivergenceInequalities

end ML2BCO
