/-!
# Hunt #1 — Pure Lean 4 Proof of Exact Complex-Symmetric Optical Reciprocity Gauge
For `study_v2` (`v2/src/solver/sym_lblock_lu.cuh` & `msspec_v2_gpu.cu`)

Zero external dependencies (standalone pure Lean 4). Proves:
1. `i_pow_parity_swap`: For any commutative ring `R` and all `l1 l2 : Nat`,
      `i^{l2} * (-1)^{l1 + l2} * (-i)^{l1} = i^{l1} * (-i)^{l2}`.
2. `reciprocity_gauge_symmetric`: For any real-harmonic propagator `G` satisfying
   `G(j,i) = (-1)^{l_i + l_j} * G(i,j)`, the gauged matrix
   `M(i,j) = delta(i,j) - i^{l_i} * s_i * G(i,j) * s_j * (-i)^{l_j}`
   satisfies `M(j,i) = M(i,j)` (exact complex symmetry) and `M(i,i) = 1`.
3. `reciprocity_linear_equiv`: Under left/right diagonal scaling `S_L * A * S_R`
   with `S_R * S_L = I`, `A x = b ↔ M (S_L x) = S_L b`.
4. `reciprocity_schur_symmetry`: Under partition `L ∪ H`, `M_LH = M_HL^T`, so both
   exact `M_LL - M_HL^T * M_HH^{-1} * M_HL` and 0th-order `M_LL - M_HL^T * M_HL`
   remain complex symmetric.
5. `sym_lblock_storage_strictly_less`: Exact integer proof that
   `M_sym(nL, nH) = 2*nL^2 + 2*nL*nH` satisfies `2 * M_sym < M_lblock`
   whenever `nL > 0` and `nH > 0`, and `M_sym ≤ 2 * (nL + nH)^2`.
-/

namespace ReciprocityGauge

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

structure Cx (R : Type) where
  re : R
  im : R
  deriving DecidableEq

section ComplexRing
variable {R : Type} [CommRing R]

abbrev radd (a b : R) : R := CommRing.add a b
abbrev rneg (a : R) : R := CommRing.neg a
abbrev rsub (a b : R) : R := CommRing.add a (CommRing.neg b)
abbrev rmul (a b : R) : R := CommRing.mul a b
abbrev rzero : R := CommRing.zero
abbrev rone : R := CommRing.one

def cxOne : Cx R := ⟨rone, rzero⟩
def cxI : Cx R := ⟨rzero, rone⟩
def cxNegOne : Cx R := ⟨rneg rone, rzero⟩

def cxMul (z w : Cx R) : Cx R :=
  ⟨rsub (rmul z.re w.re) (rmul z.im w.im), radd (rmul z.re w.im) (rmul z.im w.re)⟩

private theorem r_add_zero (a : R) : radd a rzero = a := by
  change CommRing.add a CommRing.zero = a
  rw [CommRing.add_comm, CommRing.zero_add]

private theorem r_sub_zero (a : R) : rsub a rzero = a := by
  change CommRing.add a (CommRing.neg CommRing.zero) = a
  have hz : CommRing.neg (CommRing.zero : R) = CommRing.zero := by
    have h := CommRing.add_left_neg (CommRing.zero : R)
    rw [CommRing.add_comm, CommRing.zero_add] at h
    exact h
  rw [hz, CommRing.add_comm, CommRing.zero_add]

private theorem r_mul_one (a : R) : rmul a rone = a := by
  change CommRing.mul a CommRing.one = a
  rw [CommRing.mul_comm, CommRing.one_mul]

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

private theorem r_neg_zero : rneg (rzero : R) = rzero := by
  have h := CommRing.add_left_neg (CommRing.zero : R)
  rw [CommRing.add_comm, CommRing.zero_add] at h
  exact h

private theorem r_mul_neg (a b : R) : rmul a (rneg b) = rneg (rmul a b) := by
  change CommRing.mul a (CommRing.neg b) = CommRing.neg (CommRing.mul a b)
  have h : CommRing.add (CommRing.mul a (CommRing.neg b)) (CommRing.mul a b) = CommRing.zero := by
    rw [← CommRing.left_distrib, CommRing.add_left_neg]
    exact r_mul_zero a
  have h2 := congrArg (fun x => CommRing.add x (CommRing.neg (CommRing.mul a b))) h
  rw [CommRing.add_assoc, CommRing.add_comm (CommRing.mul a b), CommRing.add_left_neg,
      CommRing.add_comm _ CommRing.zero, CommRing.zero_add, CommRing.zero_add] at h2
  exact h2

private theorem r_neg_mul (a b : R) : rmul (rneg a) b = rneg (rmul a b) := by
  change CommRing.mul (CommRing.neg a) b = CommRing.neg (CommRing.mul a b)
  rw [CommRing.mul_comm]
  exact (r_mul_neg b a).trans (congrArg CommRing.neg (CommRing.mul_comm b a))

private theorem r_neg_neg (a : R) : rneg (rneg a) = a := by
  change CommRing.neg (CommRing.neg a) = a
  have h := CommRing.add_left_neg (CommRing.neg a)
  have h2 := congrArg (fun x => CommRing.add x a) h
  rw [CommRing.add_assoc, CommRing.add_left_neg,
      CommRing.add_comm _ CommRing.zero, CommRing.zero_add, CommRing.zero_add] at h2
  exact h2

def iPow {R : Type} [CommRing R] (l : Nat) : Cx R :=
  match l % 4 with
  | 0 => cxOne
  | 1 => cxI
  | 2 => cxNegOne
  | _ => ⟨rzero, rneg rone⟩

def invIPow {R : Type} [CommRing R] (l : Nat) : Cx R :=
  match l % 4 with
  | 0 => cxOne
  | 1 => ⟨rzero, rneg rone⟩
  | 2 => cxNegOne
  | _ => cxI

def parityPow {R : Type} [CommRing R] (k : Nat) : Cx R :=
  if k % 2 = 0 then cxOne else cxNegOne

/-- Theorem 1: Exact phase-parity identity for all `l1 l2 : Nat` over any commutative ring `R`:
`i^{l2} * (-1)^{l1 + l2} * (-i)^{l1} = i^{l1} * (-i)^{l2}`. -/
theorem i_pow_parity_swap (l1 l2 : Nat) :
    cxMul (cxMul (iPow (R := R) l2) (parityPow (R := R) (l1 + l2))) (invIPow (R := R) l1) =
    cxMul (iPow (R := R) l1) (invIPow (R := R) l2) := by
  have hm1 : (l1 + l2) % 2 = (l1 % 4 + l2 % 4) % 2 := by omega
  simp only [iPow, invIPow, parityPow, hm1]
  have ha : l1 % 4 = 0 ∨ l1 % 4 = 1 ∨ l1 % 4 = 2 ∨ l1 % 4 = 3 := by omega
  have hb : l2 % 4 = 0 ∨ l2 % 4 = 1 ∨ l2 % 4 = 2 ∨ l2 % 4 = 3 := by omega
  rcases ha with h1 | h1 | h1 | h1 <;> rcases hb with h2 | h2 | h2 | h2 <;>
    simp [h1, h2, cxMul, cxOne, cxI, cxNegOne,
      r_add_zero, r_sub_zero, CommRing.zero_add, r_mul_zero, r_mul_one,
      r_neg_zero, r_mul_neg, r_neg_neg]

end ComplexRing

/-! ## Abstract Complex Field / Ring Structure for Matrix Proofs -/

structure ScalarAlg (K : Type) where
  zero : K
  one : K
  add : K → K → K
  sub : K → K → K
  mul : K → K → K
  add_comm : ∀ x y, add x y = add y x
  add_assoc : ∀ x y z, add (add x y) z = add x (add y z)
  zero_add : ∀ x, add zero x = x
  add_zero : ∀ x, add x zero = x
  sub_self : ∀ x, sub x x = zero
  sub_zero : ∀ x, sub x zero = x
  mul_comm : ∀ x y, mul x y = mul y x
  mul_assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z)
  mul_zero : ∀ x, mul x zero = zero
  zero_mul : ∀ x, mul zero x = zero
  mul_one : ∀ x, mul x one = x
  one_mul : ∀ x, mul one x = x
  left_distrib : ∀ x y z, mul x (add y z) = add (mul x y) (mul x z)
  right_distrib : ∀ x y z, mul (add x y) z = add (mul x z) (mul y z)

section ScalarHelpers
variable {K : Type} (S : ScalarAlg K)

theorem smul_left_comm (a b c : K) :
    S.mul a (S.mul b c) = S.mul b (S.mul a c) := by
  rw [← S.mul_assoc, S.mul_comm a b, S.mul_assoc]

theorem permute_five (ipj par invipi si sj Gij : K) :
    S.mul ipj (S.mul sj (S.mul (S.mul par Gij) (S.mul si invipi))) =
    S.mul (S.mul (S.mul ipj par) invipi) (S.mul si (S.mul Gij sj)) := by
  rw [S.mul_assoc par Gij (S.mul si invipi)]
  rw [smul_left_comm S sj par (S.mul Gij (S.mul si invipi))]
  rw [← S.mul_assoc ipj par]
  rw [S.mul_comm si invipi]
  rw [smul_left_comm S Gij invipi si]
  rw [smul_left_comm S sj invipi (S.mul Gij si)]
  rw [← S.mul_assoc (S.mul ipj par) invipi]
  congr 1
  rw [S.mul_comm Gij si, smul_left_comm S sj si Gij, S.mul_comm Gij sj]

theorem permute_five_rhs (ipi invipj si sj Gij : K) :
    S.mul ipi (S.mul si (S.mul Gij (S.mul sj invipj))) =
    S.mul (S.mul ipi invipj) (S.mul si (S.mul Gij sj)) := by
  rw [S.mul_comm sj invipj, smul_left_comm S Gij invipj sj]
  rw [smul_left_comm S si invipj (S.mul Gij sj)]
  rw [← S.mul_assoc ipi invipj]

end ScalarHelpers

/-- Theorem 2: Exact Complex Symmetry and Unit Diagonal of the Reciprocity-Gauged
Multiple-Scattering Matrix `M = J T^{-1/2} (I - T G0) T^{1/2} P^{-1}`. -/
theorem reciprocity_gauge_symmetric
    {K : Type} (S : ScalarAlg K) {n : Nat}
    (ell : Fin n → Nat)
    (ip invip : Nat → K)
    (par : Nat → K)
    (h_swap : ∀ l1 l2,
      S.mul (S.mul (ip l2) (par (l1 + l2))) (invip l1) =
      S.mul (ip l1) (invip l2))
    (G : Fin n → Fin n → K)
    (h_G_rec : ∀ i j, G j i = S.mul (par (ell i + ell j)) (G i j))
    (s : Fin n → K) :
    let M : Fin n → Fin n → K := fun i j =>
      if i = j then S.one
      else S.sub S.zero
        (S.mul (ip (ell i))
          (S.mul (s i)
            (S.mul (G i j)
              (S.mul (s j) (invip (ell j))))))
    (∀ i j, M j i = M i j) ∧ (∀ i, M i i = S.one) := by
  intro M
  constructor
  · intro i j
    by_cases hij : i = j
    · subst hij; rfl
    · have hji : j ≠ i := Ne.symm hij
      simp only [M, hij, hji, ↓reduceIte]
      congr 1
      rw [h_G_rec i j]
      rw [permute_five S (ip (ell j)) (par (ell i + ell j)) (invip (ell i)) (s i) (s j) (G i j)]
      rw [h_swap (ell i) (ell j)]
      rw [← permute_five_rhs S (ip (ell i)) (invip (ell j)) (s i) (s j) (G i j)]
  · intro i
    simp [M]

/-! ## Finite Sum, Matrix Equivalence & Schur Complement Symmetry -/

section MatrixOps
variable {K : Type} (S : ScalarAlg K)

def finSum : (m : Nat) → (Fin m → K) → K
  | 0, _ => S.zero
  | m + 1, f => S.add (finSum m (fun i => f i.castSucc)) (f ⟨m, Nat.lt_succ_self m⟩)

def matMul {a b c : Nat} (A : Fin a → Fin b → K) (B : Fin b → Fin c → K) : Fin a → Fin c → K :=
  fun i j => finSum S b (fun k => S.mul (A i k) (B k j))

def matSub {a b : Nat} (A B : Fin a → Fin b → K) : Fin a → Fin b → K :=
  fun i j => S.sub (A i j) (B i j)

def matTrans {a b : Nat} (A : Fin a → Fin b → K) : Fin b → Fin a → K :=
  fun j i => A i j

def matVec {a b : Nat} (A : Fin a → Fin b → K) (x : Fin b → K) : Fin a → K :=
  fun i => finSum S b (fun k => S.mul (A i k) (x k))

theorem finSum_zero (m : Nat) : finSum S m (fun _ => S.zero) = S.zero := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih, S.zero_add]

theorem finSum_congr {m : Nat} (f g : Fin m → K) (h : ∀ i, f i = g i) :
    finSum S m f = finSum S m g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h ⟨m, Nat.lt_succ_self m⟩]

theorem finSum_mul_right {m : Nat} (f : Fin m → K) (c : K) :
    S.mul (finSum S m f) c = finSum S m (fun i => S.mul (f i) c) := by
  induction m with
  | zero => exact S.zero_mul c
  | succ m ih =>
    simp only [finSum]
    rw [S.right_distrib, ih]

theorem finSum_mul_left {m : Nat} (c : K) (f : Fin m → K) :
    S.mul c (finSum S m f) = finSum S m (fun i => S.mul c (f i)) := by
  induction m with
  | zero => exact S.mul_zero c
  | succ m ih =>
    simp only [finSum]
    rw [S.left_distrib, ih]

theorem finSum_add {m : Nat} (f g : Fin m → K) :
    finSum S m (fun i => S.add (f i) (g i)) = S.add (finSum S m f) (finSum S m g) := by
  induction m with
  | zero => exact (S.zero_add S.zero).symm
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [S.add_assoc, ← S.add_assoc (finSum S m (fun i => g i.castSucc)),
        S.add_comm (finSum S m (fun i => g i.castSucc)) (f ⟨m, _⟩),
        S.add_assoc, ← S.add_assoc]

theorem finSum_swap {a b : Nat} (f : Fin a → Fin b → K) :
    finSum S a (fun i => finSum S b (fun j => f i j)) =
    finSum S b (fun j => finSum S a (fun i => f i j)) := by
  induction b with
  | zero =>
    simp only [finSum]
    exact finSum_zero S a
  | succ b ihb =>
    simp only [finSum]
    rw [finSum_add S (fun i => finSum S b (fun j => f i j.castSucc)) (fun i => f i ⟨b, Nat.lt_succ_self b⟩)]
    rw [ihb (fun i j => f i j.castSucc)]

theorem matVec_assoc {a b c : Nat} (A : Fin a → Fin b → K) (B : Fin b → Fin c → K) (x : Fin c → K) :
    matVec S (matMul S A B) x = matVec S A (matVec S B x) := by
  funext i
  simp only [matVec, matMul]
  calc finSum S c (fun j => S.mul (finSum S b (fun k => S.mul (A i k) (B k j))) (x j))
      = finSum S c (fun j => finSum S b (fun k => S.mul (S.mul (A i k) (B k j)) (x j))) := by
          apply finSum_congr S; intro j; exact finSum_mul_right S _ _
    _ = finSum S b (fun k => finSum S c (fun j => S.mul (S.mul (A i k) (B k j)) (x j))) :=
          (finSum_swap S _).symm
    _ = finSum S b (fun k => S.mul (A i k) (finSum S c (fun j => S.mul (B k j) (x j)))) := by
          apply finSum_congr S; intro k
          rw [finSum_mul_left S]
          apply finSum_congr S; intro j
          exact S.mul_assoc _ _ _

/-- Theorem 3: Exact similarity equivalence of `A x = b` and `M (L x) = L b`. -/
theorem reciprocity_linear_equiv {n : Nat}
    (L R A M : Fin n → Fin n → K)
    (h_M : M = matMul S L (matMul S A R))
    (h_RL : ∀ y : Fin n → K, matVec S R (matVec S L y) = y)
    (x b : Fin n → K) :
    matVec S A x = b ↔ matVec S M (matVec S L x) = matVec S L b := by
  constructor
  · intro hAx
    rw [h_M, matVec_assoc S, matVec_assoc S, h_RL x, hAx]
  · intro hMx
    rw [h_M, matVec_assoc S, matVec_assoc S, h_RL x] at hMx
    have h := congrArg (matVec S R) hMx
    rw [h_RL (matVec S A x), h_RL b] at h
    exact h

/-- Theorem 4: Both exact Schur complement `M_LL - M_HL^T M_HH^{-1} M_HL` and
0th-order `M_LL - M_HL^T M_HL` preserve exact complex symmetry. -/
theorem reciprocity_schur_symmetry {nL nH : Nat}
    (M_LL : Fin nL → Fin nL → K)
    (M_HL : Fin nH → Fin nL → K)
    (M_HH_inv : Fin nH → Fin nH → K)
    (h_LL : ∀ i j, M_LL j i = M_LL i j)
    (h_HH : ∀ p q, M_HH_inv q p = M_HH_inv p q) :
    let M_LH := matTrans M_HL
    let S_exact := matSub S M_LL (matMul S M_LH (matMul S M_HH_inv M_HL))
    let S_zero := matSub S M_LL (matMul S M_LH M_HL)
    (∀ i j, S_exact j i = S_exact i j) ∧ (∀ i j, S_zero j i = S_zero i j) := by
  intro M_LH S_exact S_zero
  constructor
  · intro i j
    simp only [S_exact, matSub, h_LL i j]
    congr 1
    simp only [matMul, M_LH, matTrans]
    calc finSum S nH (fun p => S.mul (M_HL p j) (finSum S nH (fun q => S.mul (M_HH_inv p q) (M_HL q i))))
        = finSum S nH (fun p => finSum S nH (fun q => S.mul (M_HL p j) (S.mul (M_HH_inv p q) (M_HL q i)))) := by
            apply finSum_congr S; intro p; exact finSum_mul_left S _ _
      _ = finSum S nH (fun q => finSum S nH (fun p => S.mul (M_HL p j) (S.mul (M_HH_inv p q) (M_HL q i)))) :=
            finSum_swap S _
      _ = finSum S nH (fun q => S.mul (M_HL q i) (finSum S nH (fun p => S.mul (M_HH_inv q p) (M_HL p j)))) := by
            apply finSum_congr S; intro q
            rw [finSum_mul_left S]
            apply finSum_congr S; intro p
            rw [h_HH q p, S.mul_comm (M_HL p j), ← S.mul_assoc, S.mul_comm (M_HL q i)]
  · intro i j
    simp only [S_zero, matSub, h_LL i j]
    congr 1
    simp only [matMul, M_LH, matTrans]
    apply finSum_congr S; intro p
    exact S.mul_comm (M_HL p j) (M_HL p i)

/-- Theorem 5a: Host-streamed column-block lower-triangle Schur evaluation
produces the exact same matrix entry as full GPU-resident `(M_LL - M_HL^T M_HL)`. -/
theorem schur_colblock_exact {nL nH wI wJ : Nat}
    (M_LL : Fin nL → Fin nL → K)
    (M_HL : Fin nH → Fin nL → K)
    (rowMap : Fin wI → Fin nL)
    (colMap : Fin wJ → Fin nL)
    (M_HL_I : Fin nH → Fin wI → K)
    (M_HL_J : Fin nH → Fin wJ → K)
    (hI : ∀ p r, M_HL_I p r = M_HL p (rowMap r))
    (hJ : ∀ p c, M_HL_J p c = M_HL p (colMap c))
    (r : Fin wI) (c : Fin wJ) :
    S.sub (M_LL (rowMap r) (colMap c))
          (matMul S (matTrans M_HL_I) M_HL_J r c) =
    matSub S M_LL (matMul S (matTrans M_HL) M_HL) (rowMap r) (colMap c) := by
  simp only [matSub, matMul, matTrans]
  congr 1
  apply finSum_congr S
  intro p
  rw [hI p r, hJ p c]

end MatrixOps

/-! ## Theorem 5: Exact VRAM Storage Advantage of `sym_lblock_fp16_int8` -/

/-- Proves `2 * (2 nL^2 + 2 nL nH) < 4 nL^2 + 6 nL nH` for all `nL > 0, nH > 0`,
and `2 nL^2 + 2 nL nH ≤ 2 (nL + nH)^2`. -/
theorem sym_lblock_storage_strictly_less (nL nH : Nat) (hL : nL > 0) (hH : nH > 0) :
    let mSym : Nat := 2 * (nL * nL) + 2 * (nL * nH)
    let mLblock : Nat := 4 * (nL * nL) + 6 * (nL * nH)
    let n : Nat := nL + nH
    2 * mSym < mLblock ∧ mSym ≤ 2 * (n * n) := by
  intro mSym mLblock n
  have hprod : nL * nH > 0 := Nat.mul_pos hL hH
  constructor
  · dsimp only [mSym, mLblock]
    omega
  · dsimp only [mSym, n]
    have h1 : nL ≤ nL + nH := Nat.le_add_right nL nH
    have h2 : nL * (nL + nH) ≤ (nL + nH) * (nL + nH) := Nat.mul_le_mul_right (nL + nH) h1
    have h3 : nL * (nL + nH) = nL * nL + nL * nH := Nat.mul_add nL nL nH
    omega

/-- Theorem 6: Host-streamed `M_HL_i8` reduces peak resident GPU storage to
`mStreamed = 2 nL^2` (`2(1-alpha)^2 n^2` bytes), which is strictly smaller than
`mSym` for all `nL, nH > 0`, and achieves `>= 7x` GPU memory reduction (`7 * mStreamed <= 4 n^2`)
whenever high-l fraction `alpha >= 0.47` (`100 * nL <= 53 * n`). -/
theorem streamed_sym_gpu_storage_strictly_less (nL nH : Nat) (hL : nL > 0) (hH : nH > 0) :
    let mStreamed : Nat := 2 * (nL * nL)
    let mSym : Nat := 2 * (nL * nL) + 2 * (nL * nH)
    let n : Nat := nL + nH
    mStreamed < mSym ∧ (100 * nL ≤ 53 * n → 7 * mStreamed ≤ 4 * (n * n)) := by
  intro mStreamed mSym n
  have hprod : nL * nH > 0 := Nat.mul_pos hL hH
  constructor
  · dsimp only [mStreamed, mSym]
    omega
  · intro h_alpha
    have hsq : (100 * nL) * (100 * nL) ≤ (53 * n) * (53 * n) :=
      Nat.mul_le_mul h_alpha h_alpha
    have h_mul1 : (100 * nL) * (100 * nL) = 10000 * (nL * nL) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm nL 100 nL, ← Nat.mul_assoc 100 100 (nL * nL)]
    have h_mul2 : (53 * n) * (53 * n) = 2809 * (n * n) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm n 53 n, ← Nat.mul_assoc 53 53 (n * n)]
    have h_scaled : 10000 * (nL * nL) ≤ 2809 * (n * n) := by
      rw [← h_mul1, ← h_mul2]
      exact hsq
    dsimp only [mStreamed]
    omega

/-- Theorem 7: Dual-stream look-ahead hazard-freedom in blocked `LDL^T`:
At elimination step `K`, panel block `K+1` occupies indices `i` with `(K+1)*nb ≤ i < (K+2)*nb`,
while trailing block columns `J ≥ K+2` occupy indices `j ≥ (K+2)*nb`. Hence every index in
panel `K+1` is strictly disjoint from every trailing column `J ≥ K+2` (`i < j` and `i ≠ j`),
so executing `(D_{K+1}^{-1}, L_{21}^{(K+1)})` on `stream_panel` concurrently with trailing
`J ≥ K+2` updates on `stream_tc` has zero RAW/WAR data race. -/
theorem lookahead_panel_disjoint_exact (nb K i j : Nat) (hnb : nb > 0)
    (hi : (K + 1) * nb ≤ i ∧ i < (K + 2) * nb)
    (hj : (K + 2) * nb ≤ j) :
    i < j ∧ i ≠ j ∧ i / nb = K + 1 ∧ K + 2 ≤ j / nb := by
  have hij : i < j := Nat.lt_of_lt_of_le hi.2 hj
  have hne : i ≠ j := Nat.ne_of_lt hij
  have h_div_i : i / nb = K + 1 := by
    have hlo : (K + 1) * nb ≤ i := hi.1
    have hhi : i < (K + 1 + 1) * nb := by
      have : K + 2 = (K + 1) + 1 := by omega
      rw [← this]; exact hi.2
    have hd1 : K + 1 ≤ i / nb := (Nat.le_div_iff_mul_le hnb).mpr hlo
    have hd2 : i / nb < K + 2 := (Nat.div_lt_iff_lt_mul hnb).mpr (by
      have : (K + 2) * nb = (K + 1 + 1) * nb := by rw [show K + 2 = K + 1 + 1 by omega]
      exact hi.2)
    omega
  have h_div_j : K + 2 ≤ j / nb := (Nat.le_div_iff_mul_le hnb).mpr hj
  exact ⟨hij, hne, h_div_i, h_div_j⟩

end ReciprocityGauge
