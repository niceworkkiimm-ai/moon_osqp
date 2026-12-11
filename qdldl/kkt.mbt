///|
/// Upper-triangular OSQP KKT system assembler with precomputed index maps for
/// `O(m)` in-place updates of `-diag(rho)^{-1}` without symbolic refactorization:
///
/// ```text
/// K = [ P + sigma * I_n      A^T          ]
///     [       A         -diag(rho)^{-1}   ]
/// ```
pub struct KktSystem {
  n : Int32
  m : Int32
  kkt_mat : @csc.CscMatrix
  p_diag_to_kkt : Array[Int32]
  p_base_diag : Array[Double]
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
  let p_diag_to_kkt = Array::make(n, 0)
  let p_base_diag = Array::make(n, 0.0)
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
      if i == j {
        saw_diag = true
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

  // Next m columns: A^T (column i of A^T is row i of A) + bottom-right diagonal -rho_inv[i]
  let a_t = a_mat.transpose()
  for i in 0..<m {
    let col_kkt = n + i
    col_ptr[col_kkt] = values.length()
    for p in a_t.col_ptr[i]..<a_t.col_ptr[i + 1] {
      // Row indices in a_t are in [0, n) and strictly sorted!
      row_ind.push(a_t.row_ind[p])
      values.push(a_t.values[p])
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
    Ok(_) => Ok({ n, m, kkt_mat, p_diag_to_kkt, p_base_diag, rho_to_kkt, ws, })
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
