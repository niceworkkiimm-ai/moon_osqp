///|
/// Optional dynamic pivot regularization policy for quasi-definite systems
/// whose top-left `primal_dim` block is positive semidefinite and bottom-right
/// block is negative definite.
#derive(Eq, Debug)
pub(all) struct DynamicReg {
  enabled : Bool
  primal_dim : Int32
  eps : Double
}

///|
/// Disable dynamic pivot regularization (fail on exact zero pivots).
pub fn DynamicReg::none() -> DynamicReg {
  { enabled: false, primal_dim: 0, eps: 0.0, }
}

///|
/// Enable quasi-definite dynamic regularization with threshold `eps` (e.g. `1e-12`).
pub fn DynamicReg::quasi_definite(
  primal_dim : Int32,
  eps~ : Double = 1.0e-12,
) -> DynamicReg {
  { enabled: true, primal_dim, eps, }
}

///|
/// Pre-allocated workspace and factor storage for zero-allocation numeric
/// factorization `K = L * D * L^T` and triangular back-solves.
pub struct QdldlWorkspace {
  symbolic : SymbolicLdl
  li : Array[Int32]
  lx : Array[Double]
  d : Array[Double]
  d_inv : Array[Double]
  mut positive_pivots : Int32
  mut regularized_pivots : Int32
  // Internal reusable work buffers (zero allocations per refactor!)
  y_markers : Array[Bool]
  y_idx : Array[Int32]
  elim_buffer : Array[Int32]
  l_next_space : Array[Int32]
  y_vals : Array[Double]
  refine_res : Array[Double]
  refine_delta : Array[Double]
}

///|
/// Allocate a reusable numeric workspace from a `SymbolicLdl` analysis.
pub fn QdldlWorkspace::new(symbolic : SymbolicLdl) -> QdldlWorkspace {
  let n = symbolic.n
  let sum_lnz = symbolic.sum_lnz
  {
    symbolic,
    li: Array::make(sum_lnz, 0),
    lx: Array::make(sum_lnz, 0.0),
    d: Array::make(n, 0.0),
    d_inv: Array::make(n, 0.0),
    positive_pivots: 0,
    regularized_pivots: 0,
    y_markers: Array::make(n, false),
    y_idx: Array::make(n, 0),
    elim_buffer: Array::make(n, 0),
    l_next_space: Array::make(n, 0),
    y_vals: Array::make(n, 0.0),
    refine_res: Array::make(n, 0.0),
    refine_delta: Array::make(n, 0.0),
  }
}

///|
/// Number of positive entries in `D` from the most recent factorization.
pub fn QdldlWorkspace::positive_inertia(self : QdldlWorkspace) -> Int32 {
  self.positive_pivots
}

///|
/// Number of pivots stabilized by dynamic regularization during the last factorization.
pub fn QdldlWorkspace::regularized_count(self : QdldlWorkspace) -> Int32 {
  self.regularized_pivots
}

///|
/// Read a copy of the diagonal factor `D`.
pub fn QdldlWorkspace::diagonal(self : QdldlWorkspace) -> Array[Double] {
  self.d.copy()
}

///|
/// Perform numeric factorization `K = L * D * L^T` into pre-allocated buffers.
/// `k_upper` MUST share the identical sparsity pattern used in `compute_symbolic`.
pub fn QdldlWorkspace::factor(
  self : QdldlWorkspace,
  k_upper : @csc.CscMatrix,
  reg~ : DynamicReg = DynamicReg::none(),
) -> Result[Unit, QdldlError] {
  let n = self.symbolic.n
  if k_upper.nrows != n || k_upper.ncols != n {
    return Err(DimensionMismatch("k_upper dimensions do not match SymbolicLdl"))
  }
  let lp = self.symbolic.lp
  let etree = self.symbolic.etree
  for i in 0..<n {
    self.y_markers[i] = false
    self.y_vals[i] = 0.0
    self.l_next_space[i] = lp[i]
  }

  let mut pos_count = 0
  let mut reg_count = 0

  for k in 0..<n {
    let col_start = k_upper.col_ptr[k]
    let col_end = k_upper.col_ptr[k + 1]
    if col_start == col_end || k_upper.row_ind[col_end - 1] != k {
      return Err(MissingDiagonal(k))
    }

    self.y_markers[k] = true
    let mut dk = k_upper.values[col_end - 1]
    self.y_vals[k] = 0.0
    let mut top = n

    // Topological reachability of row k in L
    for p in col_start..<(col_end - 1) {
      let b_row = k_upper.row_ind[p]
      let b_val = k_upper.values[p]
      self.y_vals[b_row] = b_val
      let mut next_idx = b_row
      if !self.y_markers[next_idx] {
        self.y_markers[next_idx] = true
        self.elim_buffer[0] = next_idx
        let mut nnz_e = 1
        next_idx = etree[b_row]
        while next_idx != -1 && next_idx < k {
          if self.y_markers[next_idx] {
            break
          }
          self.y_markers[next_idx] = true
          self.elim_buffer[nnz_e] = next_idx
          nnz_e = nnz_e + 1
          next_idx = etree[next_idx]
        }
        while nnz_e > 0 {
          nnz_e = nnz_e - 1
          top = top - 1
          self.y_idx[top] = self.elim_buffer[nnz_e]
        }
      }
    }

    // Solve across non-zero columns c_idx < k in topological order
    for idx in top..<n {
      let c_idx = self.y_idx[idx]
      let tmp_var = self.y_vals[c_idx]
      let c_start = lp[c_idx]
      let c_end = self.l_next_space[c_idx]
      for j in c_start..<c_end {
        let r = self.li[j]
        self.y_vals[r] = self.y_vals[r] - self.lx[j] * tmp_var
      }
      let write_at = self.l_next_space[c_idx]
      self.li[write_at] = k
      let l_val = tmp_var * self.d_inv[c_idx]
      self.lx[write_at] = l_val
      dk = dk - tmp_var * l_val
      self.l_next_space[c_idx] = write_at + 1

      self.y_vals[c_idx] = 0.0
      self.y_markers[c_idx] = false
    }

    self.y_markers[k] = false

    if reg.enabled {
      if k < reg.primal_dim {
        if dk < reg.eps {
          dk = reg.eps
          reg_count = reg_count + 1
        }
      } else if dk > -reg.eps {
        dk = -reg.eps
        reg_count = reg_count + 1
      }
    } else if dk == 0.0 {
      return Err(ZeroPivot(k))
    }

    if dk > 0.0 {
      pos_count = pos_count + 1
    }
    self.d[k] = dk
    self.d_inv[k] = 1.0 / dk
  }

  self.positive_pivots = pos_count
  self.regularized_pivots = reg_count
  Ok(())
}

///|
/// Solve `(L * D * L^T) x = b` in-place inside `x` (zero allocation).
pub fn QdldlWorkspace::solve_in_place(
  self : QdldlWorkspace,
  x : Array[Double],
) -> Unit {
  let n = self.symbolic.n
  let lp = self.symbolic.lp
  // Forward solve: L * u = b
  for j in 0..<n {
    let xj = x[j]
    if xj != 0.0 {
      for p in lp[j]..<lp[j + 1] {
        let r = self.li[p]
        x[r] = x[r] - self.lx[p] * xj
      }
    }
  }
  // Diagonal solve: v = D^{-1} * u
  for j in 0..<n {
    x[j] = x[j] * self.d_inv[j]
  }
  // Backward solve: L^T * x = v
  let mut j = n - 1
  while j >= 0 {
    let mut xj = x[j]
    for p in lp[j]..<lp[j + 1] {
      xj = xj - self.lx[p] * x[self.li[p]]
    }
    x[j] = xj
    j = j - 1
  }
}

///|
/// Allocate and return `x = K^{-1} * b`.
pub fn QdldlWorkspace::solve(
  self : QdldlWorkspace,
  b : Array[Double],
) -> Array[Double] {
  let x = b.copy()
  self.solve_in_place(x)
  x
}

///|
/// Solve `K * x = b` with `iters` steps of iterative refinement
/// (`r = b - K * x`, `delta = (L D L^T)^{-1} r`, `x <- x + delta`), crucial
/// when dynamic regularization or active-set polishing perturbations are present.
pub fn QdldlWorkspace::solve_refined_in_place(
  self : QdldlWorkspace,
  k_upper : @csc.CscMatrix,
  b : Array[Double],
  x : Array[Double],
  iters : Int32,
) -> Unit {
  let n = self.symbolic.n
  for i in 0..<n {
    x[i] = b[i]
  }
  self.solve_in_place(x)
  for _step in 0..<iters {
    // refine_res = K * x
    k_upper.sym_upper_matvec(x, self.refine_res)
    for i in 0..<n {
      self.refine_delta[i] = b[i] - self.refine_res[i]
    }
    self.solve_in_place(self.refine_delta)
    for i in 0..<n {
      x[i] = x[i] + self.refine_delta[i]
    }
  }
}
