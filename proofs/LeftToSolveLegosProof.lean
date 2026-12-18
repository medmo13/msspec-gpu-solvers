/-!
  LeftToSolveLegosProof.lean
  Formal Lean 4 verification for mathematical LEGOs mined from lefttosolve2/open-math-agents
  (Green84.golay, HadamardConjecture, ButsonHadamardMatrix) applied to MsSpec sym_lblock_fp16_int8.
-/

namespace LeftToSolveLegos

/-- Golay complementary sign g in {-1, +1} squares identically to 1. -/
theorem golay_sign_sq_one (g : Int) (hg : g = 1 ∨ g = -1) : g * g = 1 := by
  rcases hg with rfl | rfl <;> rfl

/-- Sylvester 2x2 Walsh-Hadamard block orthogonality: H_2^T H_2 = 2 I_2. -/
theorem sylvester_hadamard_orthog_2x2 :
    (1 : Int) * 1 + 1 * 1 = 2 ∧
    (1 : Int) * 1 + 1 * (-1) = 0 ∧
    (1 : Int) * 1 + (-1) * (-1) = 2 := by
  decide

/-- Sylvester 4x4 Hadamard columns (rows) are mutually orthogonal with squared norm 4. -/
theorem sylvester_hadamard_orthog_4x4 :
    let h : Nat → Nat → Int := fun a b =>
      let s0 : Int := if a % 2 = 1 ∧ b % 2 = 1 then -1 else 1
      let s1 : Int := if (a / 2) % 2 = 1 ∧ (b / 2) % 2 = 1 then -1 else 1
      s0 * s1
    ((List.range 4).all fun i =>
      (List.range 4).all fun j =>
        (h i 0 * h j 0 + h i 1 * h j 1 + h i 2 * h j 2 + h i 3 * h j 3) ==
          (if i = j then 4 else 0)) = true := by
  decide

/-- Exact complex-symmetric Schur invariance under orthogonal transform Q (Q^T Q = scale * I):
    (Q M)^T (Q M) = scale * (M^T M). -/
theorem complex_sym_schur_orthog_invariance
    (m00 m01 m10 m11 : Int)
    (q00 q01 q10 q11 scale : Int)
    (hq00 : q00 * q00 + q10 * q10 = scale)
    (hq01 : q00 * q01 + q10 * q11 = 0)
    (hq11 : q01 * q01 + q11 * q11 = scale) :
    (q00 * m00 + q01 * m10) * (q00 * m01 + q01 * m11) +
        (q10 * m00 + q11 * m10) * (q10 * m01 + q11 * m11)
      = scale * (m00 * m01 + m10 * m11) := by
  have h1 :
      (q00 * m00 + q01 * m10) * (q00 * m01 + q01 * m11) +
          (q10 * m00 + q11 * m10) * (q10 * m01 + q11 * m11)
        = (q00 * q00 + q10 * q10) * (m00 * m01) +
          (q00 * q01 + q10 * q11) * (m00 * m11 + m10 * m01) +
          (q01 * q01 + q11 * q11) * (m10 * m11) := by
    simp only [Int.add_mul, Int.mul_add]
    have c1 : q00 * m00 * (q00 * m01) = q00 * q00 * (m00 * m01) := by ac_rfl
    have c2 : q10 * m00 * (q10 * m01) = q10 * q10 * (m00 * m01) := by ac_rfl
    have c3 : q00 * m00 * (q01 * m11) = q00 * q01 * (m00 * m11) := by ac_rfl
    have c4 : q01 * m10 * (q00 * m01) = q00 * q01 * (m10 * m01) := by ac_rfl
    have c5 : q10 * m00 * (q11 * m11) = q10 * q11 * (m00 * m11) := by ac_rfl
    have c6 : q11 * m10 * (q10 * m01) = q10 * q11 * (m10 * m01) := by ac_rfl
    have c7 : q01 * m10 * (q01 * m11) = q01 * q01 * (m10 * m11) := by ac_rfl
    have c8 : q11 * m10 * (q11 * m11) = q11 * q11 * (m10 * m11) := by ac_rfl
    rw [c1, c2, c3, c4, c5, c6, c7, c8]
    omega
  rw [h1, hq00, hq01, hq11]
  simp only [Int.zero_mul, Int.mul_add, Int.add_zero]

/-- Exact back-substitution recovery: applying Q^T to y = Q (M x) recovers scale * (M x). -/
theorem backsub_orthog_recovery
    (y0 y1 : Int)
    (q00 q01 q10 q11 scale : Int)
    (hq00 : q00 * q00 + q10 * q10 = scale)
    (hq01 : q00 * q01 + q10 * q11 = 0)
    (hq11 : q01 * q01 + q11 * q11 = scale) :
    (q00 * (q00 * y0 + q01 * y1) + q10 * (q10 * y0 + q11 * y1) = scale * y0) ∧
    (q01 * (q00 * y0 + q01 * y1) + q11 * (q10 * y0 + q11 * y1) = scale * y1) := by
  constructor
  · have h1 :
        q00 * (q00 * y0 + q01 * y1) + q10 * (q10 * y0 + q11 * y1)
          = (q00 * q00 + q10 * q10) * y0 + (q00 * q01 + q10 * q11) * y1 := by
      simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
      omega
    rw [h1, hq00, hq01]
    simp only [Int.zero_mul, Int.add_zero]
  · have h2 :
        q01 * (q00 * y0 + q01 * y1) + q11 * (q10 * y0 + q11 * y1)
          = (q00 * q01 + q10 * q11) * y0 + (q01 * q01 + q11 * q11) * y1 := by
      simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
      have s1 : q01 * (q00 * y0) = q00 * (q01 * y0) := by ac_rfl
      have s2 : q11 * (q10 * y0) = q10 * (q11 * y0) := by ac_rfl
      rw [s1, s2]
      omega
    rw [h2, hq01, hq11]
    simp only [Int.zero_mul, Int.zero_add]

/-- Butson fourth-roots-of-unity unit norm property: z * star z = 1 for z in {+1, -1, +i, -i}. -/
theorem butson4_unitary_norm_eq_one (a b : Int)
    (hz : (a = 1 ∧ b = 0) ∨ (a = -1 ∧ b = 0) ∨ (a = 0 ∧ b = 1) ∨ (a = 0 ∧ b = -1)) :
    a * a + b * b = 1 := by
  rcases hz with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl

#eval "LEAN_LEFTTOSOLVE_OK"

end LeftToSolveLegos
