///|
/// Upper-triangular OSQP KKT system assembler with precomputed index maps for
/// zero-allocation in-place numeric updates of `P`, `A`, `sigma`, and
/// `-diag(rho)^{-1}` without recomputing the elimination tree:
///
/// ```text
/// K = [ P + sigma * I_n      A^T          ]
///     [       A         -diag(rho)^{-1}   ]
/// ```
pub struct KktSystem {
  n : Int32
  m : Int32
  kkt_mat : @csc.CscMatrix
  p_to_kkt : Array[Int32]
  p_is_diag : Array[Int32]
  p_diag_to_kkt : Array[Int32]
  p_base_diag : Array[Double]
  a_to_kkt : Array[Int32]
  rho_to_kkt : Array[Int32]
  ws : QdldlWorkspace
}

///|
/// Assemble the upper-triangular `(n + m) x (n + m)` KKT matrix, run symbolic
/// analysis once, and perform the initial numeric `LDL^T` factorization.
///
/// `p_upper` must be `n x n` upper-triangular (`row <= col`), and `a_mat` must
/// be `m x n`.
pub fn KktSystem::build(
  p_upper : @csc.CscMatrix,
  a_mat : @csc.CscMatrix,
  sigma : Double,
  rho_inv_vec : Array[Double],
  reg_eps~ : Double = 1.0e-12,
) -> Result[KktSystem, QdldlError] {
  let n = p_upper.ncols
  let m = a_mat.nrows
  if p_upper.nrows != n || a_mat.ncols != n || rho_inv_vec.length() != m {
    return Err(
      DimensionMismatch(
        "KKT assembly requires p_upper (n x n), a_mat (m x n), and rho_inv_vec (m)",
      ),
    )
  }

  let dim = n + m
  let col_ptr = Array::make(dim + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  let p_nnz = p_upper.nnz()
  let p_to_kkt = Array::make(p_nnz, 0)
  let p_is_diag = Array::make(p_nnz, -1)
  let p_diag_to_kkt = Array::make(n, 0)
  let p_base_diag = Array::make(n, 0.0)
  let a_nnz = a_mat.nnz()
  let a_to_kkt = Array::make(a_nnz, 0)
  let rho_to_kkt = Array::make(m, 0)

  // First n columns: upper triangle of P + sigma * I_n
  for j in 0..<n {
    col_ptr[j] = values.length()
    let mut saw_diag = false
    for p in p_upper.col_ptr[j]..<p_upper.col_ptr[j + 1] {
      let i = p_upper.row_ind[p]
      if i > j {
        return Err(NotUpperTriangular(i, j))
      }
      p_to_kkt[p] = values.length()
      if i == j {
        saw_diag = true
        p_is_diag[p] = j
        p_base_diag[j] = p_upper.values[p]
        p_diag_to_kkt[j] = values.length()
        row_ind.push(j)
        values.push(p_upper.values[p] + sigma)
      } else {
        row_ind.push(i)
        values.push(p_upper.values[p])
      }
    }
    if !saw_diag {
      p_base_diag[j] = 0.0
      p_diag_to_kkt[j] = values.length()
      row_ind.push(j)
      values.push(sigma)
    }
  }

  // Transpose A while recording original `pa` index -> KKT position
  let at_ptr = Array::make(m + 1, 0)
  for pa in 0..<a_nnz {
    let r = a_mat.row_ind[pa]
    at_ptr[r + 1] = at_ptr[r + 1] + 1
  }
  for i in 0..<m {
    at_ptr[i + 1] = at_ptr[i] + at_ptr[i + 1]
  }
  let cursor = at_ptr.copy()
  let at_rows = Array::make(a_nnz, 0)
  let at_vals = Array::make(a_nnz, 0.0)
  let at_orig_pa = Array::make(a_nnz, 0)
  for j in 0..<n {
    for pa in a_mat.col_ptr[j]..<a_mat.col_ptr[j + 1] {
      let r = a_mat.row_ind[pa]
      let dst = cursor[r]
      at_rows[dst] = j
      at_vals[dst] = a_mat.values[pa]
      at_orig_pa[dst] = pa
      cursor[r] = dst + 1
    }
  }

  // Next m columns: A^T (column i of A^T is row i of A) + bottom-right diagonal -rho_inv[i]
  for i in 0..<m {
    let col_kkt = n + i
    col_ptr[col_kkt] = values.length()
    for p in at_ptr[i]..<at_ptr[i + 1] {
      a_to_kkt[at_orig_pa[p]] = values.length()
      row_ind.push(at_rows[p])
      values.push(at_vals[p])
    }
    rho_to_kkt[i] = values.length()
    row_ind.push(col_kkt)
    values.push(-rho_inv_vec[i])
  }
  col_ptr[dim] = values.length()

  let kkt_mat : @csc.CscMatrix = {
    nrows: dim,
    ncols: dim,
    col_ptr,
    row_ind,
    values,
  }

  let symbolic = match compute_symbolic(kkt_mat) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let ws = QdldlWorkspace::new(symbolic)
  let reg = DynamicReg::quasi_definite(n, eps=reg_eps)
  match ws.factor(kkt_mat, reg~) {
    Ok(_) =>
      Ok({
        n,
        m,
        kkt_mat,
        p_to_kkt,
        p_is_diag,
        p_diag_to_kkt,
        p_base_diag,
        a_to_kkt,
        rho_to_kkt,
        ws,
      })
    Err(e) => Err(e)
  }
}

///|
/// Update `-diag(rho)^{-1}` in-place in `O(m)` and run zero-allocation numeric
/// refactorization without recomputing the elimination tree.
pub fn KktSystem::update_rho_inv(
  self : KktSystem,
  rho_inv_vec : Array[Double],
  reg_eps~ : Double = 1.0e-12,
) -> Result[Unit, QdldlError] {
  if rho_inv_vec.length() != self.m {
    return Err(DimensionMismatch("rho_inv_vec length must equal m"))
  }
  for i in 0..<self.m {
    self.kkt_mat.values[self.rho_to_kkt[i]] = -rho_inv_vec[i]
  }
  let reg = DynamicReg::quasi_definite(self.n, eps=reg_eps)
  self.ws.factor(self.kkt_mat, reg~)
}

///|
/// Update `sigma` on the primal diagonal in-place in `O(n)` and refactorize.
pub fn KktSystem::update_sigma(
  self : KktSystem,
  sigma : Double,
  reg_eps~ : Double = 1.0e-12,
) -> Result[Unit, QdldlError] {
  for j in 0..<self.n {
    self.kkt_mat.values[self.p_diag_to_kkt[j]] = self.p_base_diag[j] + sigma
  }
  let reg = DynamicReg::quasi_definite(self.n, eps=reg_eps)
  self.ws.factor(self.kkt_mat, reg~)
}

///|
/// Update the non-zero values of upper-triangular `P` in-place in `O(nnz(P))`
/// (preserving sparsity pattern) and run zero-allocation numeric refactorization.
pub fn KktSystem::update_p_values(
  self : KktSystem,
  p_values : Array[Double],
  sigma : Double,
  reg_eps~ : Double = 1.0e-12,
) -> Result[Unit, QdldlError] {
  if p_values.length() != self.p_to_kkt.length() {
    return Err(
      DimensionMismatch("p_values length does not match initial nnz(P)"),
    )
  }
  for p in 0..<p_values.length() {
    let kkt_idx = self.p_to_kkt[p]
    let diag_col = self.p_is_diag[p]
    if diag_col >= 0 {
      self.p_base_diag[diag_col] = p_values[p]
      self.kkt_mat.values[kkt_idx] = p_values[p] + sigma
    } else {
      self.kkt_mat.values[kkt_idx] = p_values[p]
    }
  }
  let reg = DynamicReg::quasi_definite(self.n, eps=reg_eps)
  self.ws.factor(self.kkt_mat, reg~)
}

///|
/// Update the non-zero values of `A` in-place in `O(nnz(A))` (preserving sparsity
/// pattern) and run zero-allocation numeric refactorization.
pub fn KktSystem::update_a_values(
  self : KktSystem,
  a_values : Array[Double],
  reg_eps~ : Double = 1.0e-12,
) -> Result[Unit, QdldlError] {
  if a_values.length() != self.a_to_kkt.length() {
    return Err(
      DimensionMismatch("a_values length does not match initial nnz(A)"),
    )
  }
  for pa in 0..<a_values.length() {
    self.kkt_mat.values[self.a_to_kkt[pa]] = a_values[pa]
  }
  let reg = DynamicReg::quasi_definite(self.n, eps=reg_eps)
  self.ws.factor(self.kkt_mat, reg~)
}

///|
/// Jointly update both `P` and `A` non-zero values in-place and perform a single
/// zero-allocation numeric `LDL^T` refactorization.
pub fn KktSystem::update_pa_values(
  self : KktSystem,
  p_values : Array[Double],
  a_values : Array[Double],
  sigma : Double,
  reg_eps~ : Double = 1.0e-12,
) -> Result[Unit, QdldlError] {
  if p_values.length() != self.p_to_kkt.length() {
    return Err(
      DimensionMismatch("p_values length does not match initial nnz(P)"),
    )
  }
  if a_values.length() != self.a_to_kkt.length() {
    return Err(
      DimensionMismatch("a_values length does not match initial nnz(A)"),
    )
  }
  for p in 0..<p_values.length() {
    let kkt_idx = self.p_to_kkt[p]
    let diag_col = self.p_is_diag[p]
    if diag_col >= 0 {
      self.p_base_diag[diag_col] = p_values[p]
      self.kkt_mat.values[kkt_idx] = p_values[p] + sigma
    } else {
      self.kkt_mat.values[kkt_idx] = p_values[p]
    }
  }
  for pa in 0..<a_values.length() {
    self.kkt_mat.values[self.a_to_kkt[pa]] = a_values[pa]
  }
  let reg = DynamicReg::quasi_definite(self.n, eps=reg_eps)
  self.ws.factor(self.kkt_mat, reg~)
}

///|
/// Solve the `(n + m)` KKT linear system in-place inside `rhs_sol`.
pub fn KktSystem::solve_in_place(
  self : KktSystem,
  rhs_sol : Array[Double],
) -> Unit {
  self.ws.solve_in_place(rhs_sol)
}

///|
/// Solve the `(n + m)` KKT linear system with `refine_iters` steps of iterative
/// refinement into `sol`.
pub fn KktSystem::solve_refined_in_place(
  self : KktSystem,
  rhs : Array[Double],
  sol : Array[Double],
  refine_iters : Int32,
) -> Unit {
  self.ws.solve_refined_in_place(self.kkt_mat, rhs, sol, refine_iters)
}
