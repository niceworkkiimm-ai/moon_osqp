///|
/// Reusable OSQP solver workspace storing scaled matrices, KKT `LDL^T` factors,
/// and pre-allocated primal-dual ADMM iteration vectors for zero-allocation
/// repeated solves and real-time warm-starting.
pub struct Workspace {
  n : Int32
  m : Int32
  mut settings : Settings
  // Original unscaled problem data (retained for exact objective & certificate checks)
  p_orig : @csc.CscMatrix
  q_orig : Array[Double]
  a_orig : @csc.CscMatrix
  l_orig : Array[Double]
  u_orig : Array[Double]
  // Equilibrated problem data
  scaling : RuizScaling
  p_scaled : @csc.CscMatrix
  q_scaled : Array[Double]
  a_scaled : @csc.CscMatrix
  l_scaled : Array[Double]
  u_scaled : Array[Double]
  // Per-row constraint classification (0: loose, 1: inequality, 2: equality) & step sizes
  constr_type : Array[Int32]
  mut rho : Double
  rho_vec : Array[Double]
  rho_inv_vec : Array[Double]
  kkt : @qdldl.KktSystem
  // Scaled ADMM state (x_tilde, z_tilde, y_tilde)
  x : Array[Double]
  z : Array[Double]
  y : Array[Double]
  // Pre-allocated scratch buffers (zero heap allocation inside main ADMM loop!)
  x_prev : Array[Double]
  z_prev : Array[Double]
  y_prev : Array[Double]
  kkt_rhs : Array[Double]
  ax_buf : Array[Double]
  px_buf : Array[Double]
  aty_buf : Array[Double]
  dx_unscaled : Array[Double]
  dy_unscaled : Array[Double]
  adx_buf : Array[Double]
  pdx_buf : Array[Double]
  atdy_buf : Array[Double]
}

///|
fn classify_constraint(li : Double, ui : Double) -> Int32 {
  if li <= -inf_bound && ui >= inf_bound {
    0
  } else if (ui - li).abs() <= eq_tol {
    2
  } else {
    1
  }
}

///|
fn clamp_rho(r : Double) -> Double {
  if r < rho_min {
    rho_min
  } else if r > rho_max {
    rho_max
  } else {
    r
  }
}

///|
fn fill_rho_vectors(
  rho : Double,
  constr_type : Array[Int32],
  rho_vec : Array[Double],
  rho_inv_vec : Array[Double],
) -> Unit {
  let m = constr_type.length()
  for i in 0..<m {
    let ri = if constr_type[i] == 0 {
      rho_min
    } else if constr_type[i] == 2 {
      clamp_rho(rho * rho_eq_factor)
    } else {
      clamp_rho(rho)
    }
    rho_vec[i] = ri
    rho_inv_vec[i] = 1.0 / ri
  }
}

///|
fn validate_settings(s : Settings) -> Result[Unit, OsqpError] {
  if s.rho <= 0.0 || s.sigma <= 0.0 {
    return Err(InvalidSettings("rho and sigma must be strictly positive"))
  }
  if s.alpha <= 0.0 || s.alpha >= 2.0 {
    return Err(InvalidSettings("over-relaxation alpha must lie in (0, 2)"))
  }
  if s.max_iter <= 0 {
    return Err(InvalidSettings("max_iter must be positive"))
  }
  if s.eps_abs < 0.0 ||
    s.eps_rel < 0.0 ||
    (s.eps_abs == 0.0 && s.eps_rel == 0.0) {
    return Err(
      InvalidSettings(
        "eps_abs and eps_rel must be non-negative and not both zero",
      ),
    )
  }
  Ok(())
}

///|
/// Initialize an OSQP `Workspace` from a validated `QpProblem` and `Settings`:
/// runs Modified Ruiz equilibration, builds the quasi-definite KKT matrix,
/// performs symbolic elimination-tree analysis, and computes initial `LDL^T` factors.
pub fn Workspace::setup(
  prob : QpProblem,
  settings~ : Settings = Settings::default(),
) -> Result[Workspace, OsqpError] {
  match validate_settings(settings) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let n = prob.q.length()
  let m = prob.l.length()

  let p_scaled = prob.p.clone()
  let q_scaled = prob.q.copy()
  let a_scaled = prob.a.clone()
  let l_scaled = prob.l.copy()
  let u_scaled = prob.u.copy()

  let scaling = equilibrate_in_place(
    p_scaled,
    q_scaled,
    a_scaled,
    l_scaled,
    u_scaled,
    settings.scaling_iters,
  )

  let constr_type = Array::make(m, 1)
  for i in 0..<m {
    constr_type[i] = classify_constraint(l_scaled[i], u_scaled[i])
  }
  let rho_init = clamp_rho(settings.rho)
  let rho_vec = Array::make(m, rho_init)
  let rho_inv_vec = Array::make(m, 1.0 / rho_init)
  fill_rho_vectors(rho_init, constr_type, rho_vec, rho_inv_vec)

  let kkt = match
    @qdldl.KktSystem::build(p_scaled, a_scaled, settings.sigma, rho_inv_vec) {
    Ok(sys) => sys
    Err(_) =>
      return Err(
        FactorizationFailed("Failed to factorize quasi-definite KKT matrix"),
      )
  }

  Ok({
    n,
    m,
    settings,
    p_orig: prob.p.clone(),
    q_orig: prob.q.copy(),
    a_orig: prob.a.clone(),
    l_orig: prob.l.copy(),
    u_orig: prob.u.copy(),
    scaling,
    p_scaled,
    q_scaled,
    a_scaled,
    l_scaled,
    u_scaled,
    constr_type,
    rho: rho_init,
    rho_vec,
    rho_inv_vec,
    kkt,
    x: Array::make(n, 0.0),
    z: Array::make(m, 0.0),
    y: Array::make(m, 0.0),
    x_prev: Array::make(n, 0.0),
    z_prev: Array::make(m, 0.0),
    y_prev: Array::make(m, 0.0),
    kkt_rhs: Array::make(n + m, 0.0),
    ax_buf: Array::make(m, 0.0),
    px_buf: Array::make(n, 0.0),
    aty_buf: Array::make(n, 0.0),
    dx_unscaled: Array::make(n, 0.0),
    dy_unscaled: Array::make(m, 0.0),
    adx_buf: Array::make(m, 0.0),
    pdx_buf: Array::make(n, 0.0),
    atdy_buf: Array::make(n, 0.0),
  })
}

///|
/// Set an unscaled primal-dual initial guess `(x0, y0)` for warm-starting
/// without refactorizing the KKT matrix.
pub fn Workspace::warm_start(
  self : Workspace,
  x0 : Array[Double],
  y0 : Array[Double],
) -> Result[Unit, OsqpError] {
  if x0.length() != self.n || y0.length() != self.m {
    return Err(
      InvalidProblemDimension("warm_start dimensions must match (n, m)"),
    )
  }
  self.scaling.scale_x_in_place(x0, self.x)
  self.scaling.scale_y_in_place(y0, self.y)
  self.a_scaled.matvec(self.x, self.z)
  for i in 0..<self.m {
    if self.z[i] < self.l_scaled[i] {
      self.z[i] = self.l_scaled[i]
    }
    if self.z[i] > self.u_scaled[i] {
      self.z[i] = self.u_scaled[i]
    }
  }
  Ok(())
}

///|
/// Read the current `Settings` attached to this `Workspace`.
pub fn Workspace::current_settings(self : Workspace) -> Settings {
  self.settings
}

///|
/// Update solver runtime settings (`max_iter`, `eps_abs`, `eps_rel`, `polish`,
/// `warm_start`, `alpha`) on an existing `Workspace` without re-running setup.
pub fn Workspace::update_settings(
  self : Workspace,
  new_settings : Settings,
) -> Result[Unit, OsqpError] {
  match validate_settings(new_settings) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  self.settings = {
    ..new_settings,
    sigma: self.settings.sigma,
    scaling_iters: self.settings.scaling_iters,
  }
  Ok(())
}

///|
/// Reset internal primal-dual ADMM iterate state to zero and restore initial `rho`.
pub fn Workspace::reset_iterates(self : Workspace) -> Unit {
  for j in 0..<self.n {
    self.x[j] = 0.0
  }
  for i in 0..<self.m {
    self.z[i] = 0.0
    self.y[i] = 0.0
  }
  let init_rho = clamp_rho(self.settings.rho)
  if (self.rho - init_rho).abs() > 1.0e-12 * init_rho && self.m > 0 {
    self.rho = init_rho
    fill_rho_vectors(self.rho, self.constr_type, self.rho_vec, self.rho_inv_vec)
    let _ = self.kkt.update_rho_inv(self.rho_inv_vec)
  }
}

///|
/// Export a snapshot of the current unscaled `QpProblem` stored in this `Workspace`
/// (reflecting any in-place updates made via `update_q`, `update_bounds`,
/// `update_p`, `update_a`, or `update_pa`).
pub fn Workspace::problem(self : Workspace) -> QpProblem {
  {
    p: self.p_orig.clone(),
    q: self.q_orig.copy(),
    a: self.a_orig.clone(),
    l: self.l_orig.copy(),
    u: self.u_orig.copy(),
  }
}

///|
fn same_sparsity(a : @csc.CscMatrix, b : @csc.CscMatrix) -> Bool {
  if a.nrows != b.nrows ||
    a.ncols != b.ncols ||
    a.col_ptr != b.col_ptr ||
    a.row_ind != b.row_ind {
    false
  } else {
    true
  }
}

///|
/// Update the numerical entries of upper-triangular `P` in-place (requiring the
/// exact same CSC sparsity pattern `col_ptr` and `row_ind` as setup) and trigger
/// zero-symbolic-allocation numeric KKT `LDL^T` refactorization.
pub fn Workspace::update_p(
  self : Workspace,
  p_new : @csc.CscMatrix,
) -> Result[Unit, OsqpError] {
  if !same_sparsity(self.p_orig, p_new) {
    return Err(
      InvalidProblemDimension(
        "update_p requires identical upper-triangular CSC sparsity pattern",
      ),
    )
  }
  for j in 0..<self.n {
    for p in p_new.col_ptr[j]..<p_new.col_ptr[j + 1] {
      let i = p_new.row_ind[p]
      if i == j && p_new.values[p] < -1.0e-12 {
        return Err(NonPositiveSemidefiniteDiagonal(j, p_new.values[p]))
      }
    }
  }
  let sc = self.scaling
  for j in 0..<self.n {
    let dj = sc.d[j]
    for p in self.p_orig.col_ptr[j]..<self.p_orig.col_ptr[j + 1] {
      let i = self.p_orig.row_ind[p]
      let v = p_new.values[p]
      self.p_orig.values[p] = v
      self.p_scaled.values[p] = sc.c * sc.d[i] * dj * v
    }
  }
  match self.kkt.update_p_values(self.p_scaled.values, self.settings.sigma) {
    Ok(_) => Ok(())
    Err(_) =>
      Err(FactorizationFailed("Failed to refactorize KKT after update_p"))
  }
}

///|
/// Update the numerical entries of `A` in-place (requiring the exact same CSC
/// sparsity pattern `col_ptr` and `row_ind` as setup) and trigger
/// zero-symbolic-allocation numeric KKT `LDL^T` refactorization.
pub fn Workspace::update_a(
  self : Workspace,
  a_new : @csc.CscMatrix,
) -> Result[Unit, OsqpError] {
  if !same_sparsity(self.a_orig, a_new) {
    return Err(
      InvalidProblemDimension(
        "update_a requires identical CSC sparsity pattern",
      ),
    )
  }
  let sc = self.scaling
  for j in 0..<self.n {
    let dj = sc.d[j]
    for pa in self.a_orig.col_ptr[j]..<self.a_orig.col_ptr[j + 1] {
      let i = self.a_orig.row_ind[pa]
      let v = a_new.values[pa]
      self.a_orig.values[pa] = v
      self.a_scaled.values[pa] = sc.e[i] * dj * v
    }
  }
  match self.kkt.update_a_values(self.a_scaled.values) {
    Ok(_) => Ok(())
    Err(_) =>
      Err(FactorizationFailed("Failed to refactorize KKT after update_a"))
  }
}

///|
/// Jointly update both `P` (upper-triangular) and `A` numerical values in-place
/// (preserving sparsity patterns) with a single numeric KKT `LDL^T` refactorization.
pub fn Workspace::update_pa(
  self : Workspace,
  p_new : @csc.CscMatrix,
  a_new : @csc.CscMatrix,
) -> Result[Unit, OsqpError] {
  if !same_sparsity(self.p_orig, p_new) {
    return Err(
      InvalidProblemDimension(
        "update_pa requires identical upper-triangular P sparsity pattern",
      ),
    )
  }
  if !same_sparsity(self.a_orig, a_new) {
    return Err(
      InvalidProblemDimension("update_pa requires identical A sparsity pattern"),
    )
  }
  for j in 0..<self.n {
    for p in p_new.col_ptr[j]..<p_new.col_ptr[j + 1] {
      let i = p_new.row_ind[p]
      if i == j && p_new.values[p] < -1.0e-12 {
        return Err(NonPositiveSemidefiniteDiagonal(j, p_new.values[p]))
      }
    }
  }
  let sc = self.scaling
  for j in 0..<self.n {
    let dj = sc.d[j]
    for p in self.p_orig.col_ptr[j]..<self.p_orig.col_ptr[j + 1] {
      let i = self.p_orig.row_ind[p]
      let v = p_new.values[p]
      self.p_orig.values[p] = v
      self.p_scaled.values[p] = sc.c * sc.d[i] * dj * v
    }
    for pa in self.a_orig.col_ptr[j]..<self.a_orig.col_ptr[j + 1] {
      let i = self.a_orig.row_ind[pa]
      let v = a_new.values[pa]
      self.a_orig.values[pa] = v
      self.a_scaled.values[pa] = sc.e[i] * dj * v
    }
  }
  match
    self.kkt.update_pa_values(
      self.p_scaled.values,
      self.a_scaled.values,
      self.settings.sigma,
    ) {
    Ok(_) => Ok(())
    Err(_) =>
      Err(FactorizationFailed("Failed to refactorize KKT after update_pa"))
  }
}

///|
/// Update the linear objective vector `q` in `O(n)` with zero matrix refactorization.
pub fn Workspace::update_q(
  self : Workspace,
  q_new : Array[Double],
) -> Result[Unit, OsqpError] {
  if q_new.length() != self.n {
    return Err(InvalidProblemDimension("q_new length must equal n"))
  }
  for j in 0..<self.n {
    self.q_orig[j] = q_new[j]
  }
  self.scaling.scale_q_in_place(self.q_orig, self.q_scaled)
  Ok(())
}

///|
/// Update constraint bounds `(l_new, u_new)` in `O(m)`. Only triggers numeric
/// KKT refactorization if a constraint changes between equality and inequality.
pub fn Workspace::update_bounds(
  self : Workspace,
  l_new : Array[Double],
  u_new : Array[Double],
) -> Result[Unit, OsqpError] {
  if l_new.length() != self.m || u_new.length() != self.m {
    return Err(InvalidProblemDimension("l_new and u_new lengths must equal m"))
  }
  for i in 0..<self.m {
    if l_new[i] > u_new[i] + 1.0e-14 {
      return Err(InvalidBoundOrder(i, l_new[i], u_new[i]))
    }
  }
  for i in 0..<self.m {
    self.l_orig[i] = l_new[i]
    self.u_orig[i] = u_new[i]
  }
  self.scaling.scale_bounds_in_place(
    self.l_orig,
    self.u_orig,
    self.l_scaled,
    self.u_scaled,
  )

  let mut type_changed = false
  for i in 0..<self.m {
    let ct = classify_constraint(self.l_scaled[i], self.u_scaled[i])
    if ct != self.constr_type[i] {
      self.constr_type[i] = ct
      type_changed = true
    }
  }
  if type_changed {
    fill_rho_vectors(self.rho, self.constr_type, self.rho_vec, self.rho_inv_vec)
    match self.kkt.update_rho_inv(self.rho_inv_vec) {
      Ok(_) => ()
      Err(_) =>
        return Err(
          FactorizationFailed(
            "Failed to refactorize KKT after bound type change",
          ),
        )
    }
  }
  Ok(())
}

///|
/// Compute `(pri_res, eps_prim, norm_prim_scale, dua_res, eps_dual, norm_dual_scale)`
/// in unscaled coordinates using pre-allocated workspace buffers.
fn Workspace::compute_residuals(
  self : Workspace,
  eps_abs : Double,
  eps_rel : Double,
) -> (Double, Double, Double, Double, Double, Double) {
  let sc = self.scaling
  // Primal residual: || E^{-1} (A_tilde x_tilde - z_tilde) ||_inf
  self.a_scaled.matvec(self.x, self.ax_buf)
  let mut pri_res = 0.0
  let mut max_ax = 0.0
  let mut max_z = 0.0
  for i in 0..<self.m {
    let ei_inv = sc.e_inv[i]
    let r = ((self.ax_buf[i] - self.z[i]) * ei_inv).abs()
    if r > pri_res {
      pri_res = r
    }
    let ax_u = (self.ax_buf[i] * ei_inv).abs()
    if ax_u > max_ax {
      max_ax = ax_u
    }
    let z_u = (self.z[i] * ei_inv).abs()
    if z_u > max_z {
      max_z = z_u
    }
  }
  let prim_scale = if max_ax > max_z { max_ax } else { max_z }
  let eps_prim = eps_abs + eps_rel * prim_scale

  // Dual residual: || (1 / c) D^{-1} (P_tilde x_tilde + q_tilde + A_tilde^T y_tilde) ||_inf
  self.p_scaled.sym_upper_matvec(self.x, self.px_buf)
  self.a_scaled.tmatvec(self.y, self.aty_buf)
  let mut dua_res = 0.0
  let mut max_px = 0.0
  let mut max_aty = 0.0
  let mut max_q = 0.0
  let cinv = sc.c_inv
  for j in 0..<self.n {
    let factor = cinv * sc.d_inv[j]
    let r = ((self.px_buf[j] + self.q_scaled[j] + self.aty_buf[j]) * factor).abs()
    if r > dua_res {
      dua_res = r
    }
    let px_u = (self.px_buf[j] * factor).abs()
    if px_u > max_px {
      max_px = px_u
    }
    let aty_u = (self.aty_buf[j] * factor).abs()
    if aty_u > max_aty {
      max_aty = aty_u
    }
    let q_u = self.q_orig[j].abs()
    if q_u > max_q {
      max_q = q_u
    }
  }
  let dual_scale = if max_px > max_aty {
    if max_px > max_q {
      max_px
    } else {
      max_q
    }
  } else if max_aty > max_q {
    max_aty
  } else {
    max_q
  }
  let eps_dual = eps_abs + eps_rel * dual_scale
  (pri_res, eps_prim, prim_scale, dua_res, eps_dual, dual_scale)
}

///|
/// Check whether `dy = y^{k+1} - y^k` certifies Farkas primal infeasibility.
fn Workspace::check_primal_infeasible(
  self : Workspace,
  eps_pinf : Double,
) -> Array[Double]? {
  if self.m == 0 {
    return None
  }
  let sc = self.scaling
  let mut norm_dy = 0.0
  for i in 0..<self.m {
    let dyi = sc.c_inv * sc.e[i] * (self.y[i] - self.y_prev[i])
    self.dy_unscaled[i] = dyi
    if dyi.abs() > norm_dy {
      norm_dy = dyi.abs()
    }
  }
  if norm_dy <= 1.0e-12 {
    return None
  }

  // Normalize dy_unscaled by norm_dy
  let inv_norm = 1.0 / norm_dy
  let mut support = 0.0
  for i in 0..<self.m {
    let dyi = self.dy_unscaled[i] * inv_norm
    self.dy_unscaled[i] = dyi
    if dyi > 0.0 {
      if self.u_orig[i] >= inf_bound {
        if dyi > eps_pinf {
          return None
        }
      } else {
        support = support + self.u_orig[i] * dyi
      }
    } else if dyi < 0.0 {
      if self.l_orig[i] <= -inf_bound {
        if -dyi > eps_pinf {
          return None
        }
      } else {
        support = support + self.l_orig[i] * dyi
      }
    }
  }
  if support >= -eps_pinf {
    return None
  }

  self.a_orig.tmatvec(self.dy_unscaled, self.atdy_buf)
  for j in 0..<self.n {
    if self.atdy_buf[j].abs() > eps_pinf {
      return None
    }
  }
  Some(self.dy_unscaled.copy())
}

///|
/// Check whether `dx = x^{k+1} - x^k` certifies Farkas dual infeasibility
/// (unbounded primal objective along recession ray `dx`).
fn Workspace::check_dual_infeasible(
  self : Workspace,
  eps_dinf : Double,
) -> Array[Double]? {
  if self.n == 0 {
    return None
  }
  let sc = self.scaling
  let mut norm_dx = 0.0
  for j in 0..<self.n {
    let dxj = sc.d[j] * (self.x[j] - self.x_prev[j])
    self.dx_unscaled[j] = dxj
    if dxj.abs() > norm_dx {
      norm_dx = dxj.abs()
    }
  }
  if norm_dx <= 1.0e-12 {
    return None
  }

  let inv_norm = 1.0 / norm_dx
  let mut q_dot_dx = 0.0
  for j in 0..<self.n {
    let dxj = self.dx_unscaled[j] * inv_norm
    self.dx_unscaled[j] = dxj
    q_dot_dx = q_dot_dx + self.q_orig[j] * dxj
  }
  if q_dot_dx >= -eps_dinf {
    return None
  }

  self.p_orig.sym_upper_matvec(self.dx_unscaled, self.pdx_buf)
  for j in 0..<self.n {
    if self.pdx_buf[j].abs() > eps_dinf {
      return None
    }
  }

  self.a_orig.matvec(self.dx_unscaled, self.adx_buf)
  for i in 0..<self.m {
    let v = self.adx_buf[i]
    let has_l = self.l_orig[i] > -inf_bound
    let has_u = self.u_orig[i] < inf_bound
    if has_l && has_u {
      if v.abs() > eps_dinf {
        return None
      }
    } else if has_l {
      if v < -eps_dinf {
        return None
      }
    } else if has_u {
      if v > eps_dinf {
        return None
      }
    }
  }
  Some(self.dx_unscaled.copy())
}

///|
/// Execute the OSQP ADMM solver loop (preserving current `(x, z, y)` if
/// `settings.warm_start == true`) and return the unscaled `Solution`.
pub fn Workspace::solve(self : Workspace) -> Solution {
  if !self.settings.warm_start {
    self.reset_iterates()
  }

  let n = self.n
  let m = self.m
  let sigma = self.settings.sigma
  let alpha = self.settings.alpha
  let one_minus_alpha = 1.0 - alpha
  let check_every = if self.settings.check_termination <= 0 {
    25
  } else {
    self.settings.check_termination
  }
  let rho_every = if self.settings.adaptive_rho_interval <= 0 {
    check_every
  } else {
    self.settings.adaptive_rho_interval
  }

  let mut status = MaxIterReached
  let mut iter_done = 0
  let mut rho_updates = 0
  let mut pri_res = 0.0
  let mut dua_res = 0.0
  let mut certificate : InfeasibilityCertificate? = None

  for iter in 1..<=self.settings.max_iter {
    iter_done = iter
    for j in 0..<n {
      self.x_prev[j] = self.x[j]
      self.kkt_rhs[j] = sigma * self.x[j] - self.q_scaled[j]
    }
    for i in 0..<m {
      self.z_prev[i] = self.z[i]
      self.y_prev[i] = self.y[i]
      self.kkt_rhs[n + i] = self.z[i] - self.rho_inv_vec[i] * self.y[i]
    }

    // 1. Solve quasi-definite KKT linear system
    self.kkt.solve_in_place(self.kkt_rhs)

    // 2. Over-relaxation, box projection, and dual update
    for j in 0..<n {
      let x_hat = self.kkt_rhs[j]
      self.x[j] = alpha * x_hat + one_minus_alpha * self.x_prev[j]
    }
    for i in 0..<m {
      let nu_i = self.kkt_rhs[n + i]
      let r_inv = self.rho_inv_vec[i]
      let z_hat = self.z_prev[i] + r_inv * (nu_i - self.y_prev[i])
      let w_i = alpha * z_hat + one_minus_alpha * self.z_prev[i]
      let mut z_new = w_i + r_inv * self.y_prev[i]
      if z_new < self.l_scaled[i] {
        z_new = self.l_scaled[i]
      }
      if z_new > self.u_scaled[i] {
        z_new = self.u_scaled[i]
      }
      self.z[i] = z_new
      self.y[i] = self.y_prev[i] + self.rho_vec[i] * (w_i - z_new)
    }

    // 3. Periodic termination & Farkas infeasibility check
    if iter % check_every == 0 || iter == self.settings.max_iter {
      let (pr, eps_p, p_scale, dr, eps_d, d_scale) = self.compute_residuals(
        self.settings.eps_abs,
        self.settings.eps_rel,
      )
      pri_res = pr
      dua_res = dr

      if pr <= eps_p && dr <= eps_d {
        status = Solved
        break
      }

      match self.check_primal_infeasible(self.settings.eps_prim_inf) {
        Some(dy) => {
          status = PrimalInfeasible
          certificate = Some(PrimalCertificate(dy))
          break
        }
        None => ()
      }

      match self.check_dual_infeasible(self.settings.eps_dual_inf) {
        Some(dx) => {
          status = DualInfeasible
          certificate = Some(DualCertificate(dx))
          break
        }
        None => ()
      }

      // 4. Adaptive rho rescaling
      if self.settings.adaptive_rho &&
        m > 0 &&
        iter % rho_every == 0 &&
        iter < self.settings.max_iter {
        let p_denom = if p_scale > 1.0e-10 { p_scale } else { 1.0 }
        let d_denom = if d_scale > 1.0e-10 { d_scale } else { 1.0 }
        let norm_pr = pr / p_denom
        let norm_dr = dr / d_denom
        if norm_pr > 1.0e-14 && norm_dr > 1.0e-14 {
          let ratio = (norm_pr / norm_dr).sqrt()
          let tol = self.settings.adaptive_rho_tolerance
          if ratio > tol || ratio < 1.0 / tol {
            let new_rho = clamp_rho(self.rho * ratio)
            if (new_rho - self.rho).abs() > 1.0e-12 * self.rho {
              self.rho = new_rho
              fill_rho_vectors(
                self.rho,
                self.constr_type,
                self.rho_vec,
                self.rho_inv_vec,
              )
              match self.kkt.update_rho_inv(self.rho_inv_vec) {
                Ok(_) => rho_updates = rho_updates + 1
                Err(_) => ()
              }
            }
          }
        }
      }
    }
  }

  // Fallback relaxed-tolerance classification (`SolvedInaccurate` at 10x tolerance)
  if status == MaxIterReached {
    let (pr, eps_p10, _, dr, eps_d10, _) = self.compute_residuals(
      self.settings.eps_abs * 10.0,
      self.settings.eps_rel * 10.0,
    )
    pri_res = pr
    dua_res = dr
    if pr <= eps_p10 && dr <= eps_d10 {
      status = SolvedInaccurate
    } else {
      match self.check_primal_infeasible(self.settings.eps_prim_inf * 10.0) {
        Some(dy) => {
          status = PrimalInfeasibleInaccurate
          certificate = Some(PrimalCertificate(dy))
        }
        None =>
          match self.check_dual_infeasible(self.settings.eps_dual_inf * 10.0) {
            Some(dx) => {
              status = DualInfeasibleInaccurate
              certificate = Some(DualCertificate(dx))
            }
            None => ()
          }
      }
    }
  }

  // 5. Optional active-set solution polishing
  let mut polished = false
  if self.settings.polish && (status == Solved || status == SolvedInaccurate) {
    match
      polish_scaled_solution(
        self.p_scaled,
        self.q_scaled,
        self.a_scaled,
        self.l_scaled,
        self.u_scaled,
        self.scaling,
        self.x,
        self.y,
        pri_res,
        dua_res,
        self.settings.polish_delta,
        self.settings.polish_refine_iters,
      ) {
      Some((x_pol, z_pol, y_pol)) => {
        for j in 0..<n {
          self.x[j] = x_pol[j]
        }
        for i in 0..<m {
          self.z[i] = z_pol[i]
          self.y[i] = y_pol[i]
        }
        let (pr_pol, eps_p, _, dr_pol, eps_d, _) = self.compute_residuals(
          self.settings.eps_abs,
          self.settings.eps_rel,
        )
        pri_res = pr_pol
        dua_res = dr_pol
        polished = true
        if pr_pol <= eps_p && dr_pol <= eps_d {
          status = Solved
        }
      }
      None => ()
    }
  }

  let x_out = self.scaling.unscale_x(self.x)
  let y_out = self.scaling.unscale_y(self.y)
  let z_out = self.scaling.unscale_z(self.z)

  let obj_val = if status == Solved ||
    status == SolvedInaccurate ||
    status == MaxIterReached {
    let mut lin = 0.0
    for j in 0..<n {
      lin = lin + self.q_orig[j] * x_out[j]
    }
    0.5 * self.p_orig.quad_form_sym_upper(x_out) + lin
  } else if status == PrimalInfeasible || status == PrimalInfeasibleInaccurate {
    inf_bound
  } else {
    -inf_bound
  }

  {
    x: x_out,
    y: y_out,
    z: z_out,
    info: {
      status,
      iter: iter_done,
      obj_val,
      pri_res,
      dua_res,
      rho_estimate: self.rho,
      rho_updates,
      polished,
    },
    certificate,
  }
}
