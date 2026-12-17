/-!
# Whole-Pipeline Evo-AutoMath Lean 4 Proofs (0 sorry)
For `study_v2` & `medmo13/msspec-gpu-solvers`:
- `phddif_mi.f`: Factorized cross-section angle contraction
- `v2_gpu_inv_mat.f`: Pair parity & upper-triangle reuse

Zero external dependencies (standalone pure Lean 4). Proves:
1. `detector_amplitude_factorization_exact`:
   In `phddif_mi.f`, the nested `(J, L_J)` sum inside `(JEPS, MI, LF)`:
     `∑_j (∑_lf M(lf) * (∑_l Y(l) * tau(l, lf, j))) * w(j)`
   equals
     `∑_lf M(lf) * (∑_l Y(l) * (∑_j tau(l, lf, j) * w(j)))`
   allowing `HARSPH`, `ATT_M`, and `(J, L_J)` contractions to be hoisted
   outside the `(JEPS, MI)` loops with zero approximation error.
2. `pair_parity_exact`:
   With symmetric interatomic distance `d(j,k) = d(k,j)` and spherical
   harmonic parity `Y(j,k,l) = sgn(l) * Y(k,j,l)` where `sgn(l) = (-1)^l`,
   computing only `k > j` recovers all `(j,k)` pair functions `Y`, `H`, `att`
   identically.
-/

namespace WholePipeline

class CommRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_comm : ∀ a b : R, add a b = add b a
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  zero_add : ∀ a : R, add zero a = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_comm : ∀ a b : R, mul a b = mul b a
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

section SumAlgebra
variable {R : Type} [CommRing R]

abbrev radd (a b : R) : R := CommRing.add a b
abbrev rmul (a b : R) : R := CommRing.mul a b
abbrev rzero : R := CommRing.zero
abbrev rone : R := CommRing.one
abbrev rneg (a : R) : R := CommRing.neg a

private theorem r_add_zero (a : R) : radd a rzero = a := by
  change CommRing.add a CommRing.zero = a
  rw [CommRing.add_comm, CommRing.zero_add]

private theorem r_mul_zero (a : R) : rmul a rzero = rzero := by
  change CommRing.mul a CommRing.zero = CommRing.zero
  have h1 : CommRing.add (CommRing.mul a CommRing.zero) (CommRing.mul a CommRing.zero) =
      CommRing.mul a CommRing.zero := by
    rw [← CommRing.left_distrib, CommRing.zero_add]
  have h2 := congrArg (CommRing.add (CommRing.neg (CommRing.mul a CommRing.zero))) h1
  rw [← CommRing.add_assoc, CommRing.add_left_neg, CommRing.zero_add] at h2
  exact h2

private theorem r_zero_mul (a : R) : rmul rzero a = rzero := by
  change CommRing.mul CommRing.zero a = CommRing.zero
  rw [CommRing.mul_comm]
  exact r_mul_zero a

private theorem right_distrib (a b c : R) : rmul (radd a b) c = radd (rmul a c) (rmul b c) := by
  change CommRing.mul (CommRing.add a b) c = CommRing.add (CommRing.mul a c) (CommRing.mul b c)
  rw [CommRing.mul_comm, CommRing.left_distrib]
  rw [CommRing.mul_comm c a, CommRing.mul_comm c b]

/-- Finite sum `∑_{k=0}^{n-1} f(k)` over any `CommRing`. -/
def finSum : Nat → (Nat → R) → R
  | 0, _ => rzero
  | n + 1, f => radd (finSum n f) (f n)

theorem finSum_congr {n : Nat} {f g : Nat → R} (h : ∀ k, k < n → f k = g k) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    have h1 := ih (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self m)))
    have h2 := h m (Nat.lt_succ_self m)
    rw [h1, h2]

theorem mul_finSum_left (c : R) (n : Nat) (f : Nat → R) :
    rmul c (finSum n f) = finSum n (fun k => rmul c (f k)) := by
  induction n with
  | zero => exact r_mul_zero c
  | succ m ih =>
    simp only [finSum]
    change CommRing.mul c (CommRing.add (finSum m f) (f m)) =
      CommRing.add (finSum m (fun k => rmul c (f k))) (rmul c (f m))
    rw [CommRing.left_distrib]
    change CommRing.add (rmul c (finSum m f)) (rmul c (f m)) = _
    rw [ih]

theorem finSum_mul_right (n : Nat) (f : Nat → R) (c : R) :
    rmul (finSum n f) c = finSum n (fun k => rmul (f k) c) := by
  induction n with
  | zero => exact r_zero_mul c
  | succ m ih =>
    simp only [finSum]
    rw [right_distrib, ih]

theorem finSum_add (n : Nat) (f g : Nat → R) :
    finSum n (fun k => radd (f k) (g k)) = radd (finSum n f) (finSum n g) := by
  induction n with
  | zero =>
    simp only [finSum]
    exact (r_add_zero rzero).symm
  | succ m ih =>
    simp only [finSum]
    rw [ih]
    change CommRing.add (CommRing.add (finSum m f) (finSum m g)) (CommRing.add (f m) (g m)) =
      CommRing.add (CommRing.add (finSum m f) (f m)) (CommRing.add (finSum m g) (g m))
    rw [← CommRing.add_assoc (CommRing.add (finSum m f) (finSum m g)) (f m) (g m)]
    rw [CommRing.add_assoc (finSum m f) (finSum m g) (f m)]
    rw [CommRing.add_comm (finSum m g) (f m)]
    rw [← CommRing.add_assoc (finSum m f) (f m) (finSum m g)]
    rw [CommRing.add_assoc (CommRing.add (finSum m f) (f m)) (finSum m g) (g m)]

theorem finSum_comm (n m : Nat) (f : Nat → Nat → R) :
    finSum n (fun i => finSum m (fun j => f i j)) =
      finSum m (fun j => finSum n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp only [finSum]
    induction m with
    | zero => rfl
    | succ k ih =>
      simp only [finSum]
      rw [← ih]
      exact (r_add_zero rzero).symm
  | succ n' ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

/--
Theorem 1 (`detector_amplitude_factorization_exact`):
Exact algebraic factorization of the cross-section angle contraction in `phddif_mi.f`.

LHS represents the original loop ordering inside `(JEPS, MI)`:
  `∑_j (∑_lf M(lf) * (∑_l Y(l) * tau(l, lf, j))) * w(j)`

RHS represents the hoisted/factorized pipeline:
  `∑_lf M(lf) * (∑_l Y(l) * (∑_j tau(l, lf, j) * w(j)))`

Since `Y`, `tau`, and `w` do not depend on `JEPS` or `MI`, `F(lf) = ∑_l Y(l) * C(l, lf)`
with `C(l, lf) = ∑_j tau(l, lf, j) * w(j)` is computed ONCE per angle `(theta, phi)`,
and each `(JEPS, MI)` step becomes an O(N_LF) dot product `∑_lf M(lf) * F(lf)`.
-/
theorem detector_amplitude_factorization_exact
    (nJ nLf nL : Nat)
    (M : Nat → R) (Y : Nat → R) (tau : Nat → Nat → Nat → R) (w : Nat → R) :
    finSum nJ (fun j =>
      rmul (finSum nLf (fun lf =>
        rmul (M lf) (finSum nL (fun l => rmul (Y l) (tau l lf j))))) (w j))
    =
    finSum nLf (fun lf =>
      rmul (M lf) (finSum nL (fun l =>
        rmul (Y l) (finSum nJ (fun j => rmul (tau l lf j) (w j)))))) := by
  have step1 :
      finSum nJ (fun j =>
        rmul (finSum nLf (fun lf =>
          rmul (M lf) (finSum nL (fun l => rmul (Y l) (tau l lf j))))) (w j))
      =
      finSum nJ (fun j =>
        finSum nLf (fun lf =>
          rmul (M lf) (finSum nL (fun l => rmul (Y l) (rmul (tau l lf j) (w j)))))) := by
    apply finSum_congr
    intro j _
    rw [finSum_mul_right]
    apply finSum_congr
    intro lf _
    change CommRing.mul (CommRing.mul (M lf) (finSum nL fun l => rmul (Y l) (tau l lf j))) (w j) =
      CommRing.mul (M lf) (finSum nL fun l => rmul (Y l) (rmul (tau l lf j) (w j)))
    rw [CommRing.mul_assoc]
    change rmul (M lf) (rmul (finSum nL fun l => rmul (Y l) (tau l lf j)) (w j)) = _
    apply congrArg (rmul (M lf))
    rw [finSum_mul_right]
    apply finSum_congr
    intro l _
    change CommRing.mul (CommRing.mul (Y l) (tau l lf j)) (w j) =
      CommRing.mul (Y l) (CommRing.mul (tau l lf j) (w j))
    rw [CommRing.mul_assoc]
  rw [step1, finSum_comm nJ nLf]
  apply finSum_congr
  intro lf _
  rw [← mul_finSum_left (M lf)]
  apply congrArg (rmul (M lf))
  rw [finSum_comm nJ nL]
  apply finSum_congr
  intro l _
  rw [← mul_finSum_left (Y l)]

end SumAlgebra

section ParityReuse
variable {R : Type} [CommRing R]

/--
Theorem 2 (`pair_parity_exact`):
Given distance symmetry `d(k, j) = d(j, k)` and spherical harmonic parity
`Y(j, k, l) = p(l) * Y(k, j, l)`, along with any radial function `h` and
attenuation factor `att` depending only on `d`, evaluating the `(j, k)` pair
when `k > j` identically determines `(k, j)`.
-/
theorem pair_parity_exact
    (Y : Nat → Nat → Nat → R) (p : Nat → R)
    (d : Nat → Nat → R) (h att : R → R)
    (hd : ∀ j k, d k j = d j k)
    (hy : ∀ j k l, Y k j l = CommRing.mul (p l) (Y j k l)) :
    ∀ j k l,
      d k j = d j k ∧
      h (d k j) = h (d j k) ∧
      att (d k j) = att (d j k) ∧
      Y k j l = CommRing.mul (p l) (Y j k l) := by
  intro j k l
  refine ⟨hd j k, ?_, ?_, hy j k l⟩
  · exact congrArg h (hd j k)
  · exact congrArg att (hd j k)

end ParityReuse

end WholePipeline
