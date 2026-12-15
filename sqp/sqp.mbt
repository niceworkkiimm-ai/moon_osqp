///|
/// Termination status of the Sequential Quadratic Programming (SQP) solver.
#derive(Eq, Debug)
pub(all) enum SqpStatus {
  Optimal
  MaxIterReached
  LineSearchStalled
  InvalidProblem(String)
}

///|
/// Configuration parameters for the damped-BFGS SQP solver.
#derive(Eq, Debug)
pub(all) struct SqpSettings {
  max_outer_iter : Int32
  tol_kkt : Double
  tol_feas : Double
  tol_step : Double
  fd_eps : Double
  armijo_c1 : Double
  max_ls_steps : Int32
  qp_settings : @osqp.Settings
}

///|
/// Default SQP settings (`tol_kkt = 1e-6`, `tol_feas = 1e-6`, 80 outer steps).
pub fn SqpSettings::default() -> SqpSettings {
  {
    max_outer_iter: 80,
    tol_kkt: 1.0e-6,
    tol_feas: 1.0e-6,
    tol_step: 1.0e-11,
    fd_eps: 1.0e-7,
    armijo_c1: 1.0e-4,
    max_ls_steps: 20,
    qp_settings: @osqp.Settings::high_accuracy(),
  }
}

///|
/// Smooth nonlinear constrained optimization problem:
/// `minimize f(x)` subject to `l_g <= g(x) <= u_g` and `x_min <= x <= x_max`.
pub struct NonlinearProblem {
  n : Int32
  m_g : Int32
  eval_f : (Array[Double]) -> Double
  grad_f : (Array[Double]) -> Array[Double]
  eval_g : (Array[Double]) -> Array[Double]
  jac_g : (Array[Double]) -> Array[Double]
  l_g : Array[Double]
  u_g : Array[Double]
  x_min : Array[Double]
  x_max : Array[Double]
}

///|
/// Construct a `NonlinearProblem` with explicit analytical gradient `grad_f`
/// and row-major `m_g x n` Jacobian `jac_g`.
pub fn NonlinearProblem::new(
  n : Int32,
  m_g : Int32,
  eval_f : (Array[Double]) -> Double,
  grad_f : (Array[Double]) -> Array[Double],
  eval_g : (Array[Double]) -> Array[Double],
  jac_g : (Array[Double]) -> Array[Double],
  l_g : Array[Double],
  u_g : Array[Double],
  x_min~ : Array[Double] = [],
  x_max~ : Array[Double] = [],
) -> NonlinearProblem {
  let xm_lo = if x_min.length() == n {
    x_min.copy()
  } else {
    Array::make(n, -@osqp.inf_bound)
  }
  let xm_hi = if x_max.length() == n {
    x_max.copy()
  } else {
    Array::make(n, @osqp.inf_bound)
  }
  {
    n,
    m_g,
    eval_f,
    grad_f,
    eval_g,
    jac_g,
    l_g: l_g.copy(),
    u_g: u_g.copy(),
    x_min: xm_lo,
    x_max: xm_hi,
  }
}

///|
/// Construct a `NonlinearProblem` using second-order central finite differences
/// (`O(h^2)`) for both `grad_f` and `jac_g`, requiring only `eval_f` and `eval_g`.
pub fn NonlinearProblem::with_central_diff(
  n : Int32,
  m_g : Int32,
  eval_f : (Array[Double]) -> Double,
  eval_g : (Array[Double]) -> Array[Double],
  l_g : Array[Double],
  u_g : Array[Double],
  x_min~ : Array[Double] = [],
  x_max~ : Array[Double] = [],
  fd_eps~ : Double = 1.0e-7,
) -> NonlinearProblem {
  let grad_f = fn(x : Array[Double]) -> Array[Double] {
    let g = Array::make(n, 0.0)
    let xp = x.copy()
    for j in 0..<n {
      let h = fd_eps * (1.0 + x[j].abs())
      let orig = xp[j]
      xp[j] = orig + h
      let fp = eval_f(xp)
      xp[j] = orig - h
      let fm = eval_f(xp)
      xp[j] = orig
      g[j] = (fp - fm) / (2.0 * h)
    }
    g
  }
  let jac_g = fn(x : Array[Double]) -> Array[Double] {
    if m_g == 0 {
      return []
    }
    let j_mat = Array::make(m_g * n, 0.0)
    let xp = x.copy()
    for j in 0..<n {
      let h = fd_eps * (1.0 + x[j].abs())
      let orig = xp[j]
      xp[j] = orig + h
      let gp = eval_g(xp)
      xp[j] = orig - h
      let gm = eval_g(xp)
      xp[j] = orig
      let inv_2h = 1.0 / (2.0 * h)
      for i in 0..<m_g {
        j_mat[i * n + j] = (gp[i] - gm[i]) * inv_2h
      }
    }
    j_mat
  }
  NonlinearProblem::new(
    n,
    m_g,
    eval_f,
    grad_f,
    eval_g,
    jac_g,
    l_g,
    u_g,
    x_min~,
    x_max~,
  )
}

///|
/// Result of a nonlinear SQP solve.
#derive(Eq, Debug)
pub(all) struct SqpResult {
  status : SqpStatus
  x : Array[Double]
  y_g : Array[Double]
  y_box : Array[Double]
  obj_val : Double
  outer_iters : Int32
  total_qp_iters : Int32
  kkt_stationarity : Double
  max_feas_violation : Double
}

///|
/// Build a fixed-sparsity upper-triangular CSC matrix storing ALL `i <= j` entries
/// so `Workspace::update_pa` never changes structural pattern across BFGS updates.
fn full_upper_csc(n : Int32, sym_dense : Array[Double]) -> @csc.CscMatrix {
  let col_ptr = Array::make(n + 1, 0)
  let nnz = n * (n + 1) / 2
  let row_ind = Array::make(nnz, 0)
  let values = Array::make(nnz, 0.0)
  let mut pos = 0
  for j in 0..<n {
    col_ptr[j] = pos
    for i in 0..<=j {
      row_ind[pos] = i
      values[pos] = sym_dense[i * n + j]
      pos = pos + 1
    }
  }
  col_ptr[n] = pos
  { nrows: n, ncols: n, col_ptr, row_ind, values, }
}

///|
/// Build a fixed-sparsity `(m_g + n) x n` CSC constraint matrix `[J_g; I_n]`
/// storing all dense slots of `J_g` plus the `n` diagonal variable-bound slots.
fn full_jacobian_box_csc(
  m_g : Int32,
  n : Int32,
  jac_dense : Array[Double],
) -> @csc.CscMatrix {
  let nrows = m_g + n
  let col_ptr = Array::make(n + 1, 0)
  let nnz = n * (m_g + 1)
  let row_ind = Array::make(nnz, 0)
  let values = Array::make(nnz, 0.0)
  let mut pos = 0
  for j in 0..<n {
    col_ptr[j] = pos
    for i in 0..<m_g {
      row_ind[pos] = i
      values[pos] = jac_dense[i * n + j]
      pos = pos + 1
    }
    row_ind[pos] = m_g + j
    values[pos] = 1.0
    pos = pos + 1
  }
  col_ptr[n] = pos
  { nrows, ncols: n, col_ptr, row_ind, values, }
}

///|
/// Evaluate total `L1` constraint violation and maximum `L_inf` violation at `x`.
fn constraint_violations(
  nlp : NonlinearProblem,
  x : Array[Double],
  gx : Array[Double],
) -> (Double, Double) {
  let mut l1 = 0.0
  let mut linf = 0.0
  for i in 0..<nlp.m_g {
    let mut v = 0.0
    if nlp.l_g[i] > -@osqp.inf_bound && nlp.l_g[i] - gx[i] > v {
      v = nlp.l_g[i] - gx[i]
    }
    if nlp.u_g[i] < @osqp.inf_bound && gx[i] - nlp.u_g[i] > v {
      v = gx[i] - nlp.u_g[i]
    }
    l1 = l1 + v
    if v > linf {
      linf = v
    }
  }
  for j in 0..<nlp.n {
    let mut v = 0.0
    if nlp.x_min[j] > -@osqp.inf_bound && nlp.x_min[j] - x[j] > v {
      v = nlp.x_min[j] - x[j]
    }
    if nlp.x_max[j] < @osqp.inf_bound && x[j] - nlp.x_max[j] > v {
      v = x[j] - nlp.x_max[j]
    }
    l1 = l1 + v
    if v > linf {
      linf = v
    }
  }
  (l1, linf)
}

///|
/// Compute Lagrangian gradient `grad_x L(x, y_g, y_box) = grad_f(x) + J_g(x)^T y_g + y_box`.
fn lagrangian_grad(
  n : Int32,
  m_g : Int32,
  gf : Array[Double],
  jg : Array[Double],
  y_g : Array[Double],
  y_box : Array[Double],
) -> Array[Double] {
  let gl = Array::make(n, 0.0)
  for j in 0..<n {
    let mut acc = gf[j] + y_box[j]
    for i in 0..<m_g {
      acc = acc + jg[i * n + j] * y_g[i]
    }
    gl[j] = acc
  }
  gl
}

///|
/// Solve a smooth nonlinear constrained program via Powell Damped-BFGS
/// Sequential Quadratic Programming (SQP) with `L1` exact-penalty line search,
/// reusing a single `moon_osqp::Workspace` via in-place `update_pa`.
pub fn solve_sqp(
  nlp : NonlinearProblem,
  x0 : Array[Double],
  settings~ : SqpSettings = SqpSettings::default(),
) -> SqpResult {
  let n = nlp.n
  let m_g = nlp.m_g
  if n <= 0 ||
    x0.length() != n ||
    nlp.l_g.length() != m_g ||
    nlp.u_g.length() != m_g ||
    nlp.x_min.length() != n ||
    nlp.x_max.length() != n {
    return {
      status: InvalidProblem("NonlinearProblem dimensions inconsistent with x0"),
      x: x0.copy(),
      y_g: [],
      y_box: [],
      obj_val: 0.0,
      outer_iters: 0,
      total_qp_iters: 0,
      kkt_stationarity: 1.0e30,
      max_feas_violation: 1.0e30,
    }
  }

  let x = x0.copy()
  // Project initial point onto variable box bounds [x_min, x_max]
  for j in 0..<n {
    if nlp.x_min[j] > -@osqp.inf_bound && x[j] < nlp.x_min[j] {
      x[j] = nlp.x_min[j]
    }
    if nlp.x_max[j] < @osqp.inf_bound && x[j] > nlp.x_max[j] {
      x[j] = nlp.x_max[j]
    }
  }

  // Initialize SPD Hessian approximation B_0 = I_n
  let b_dense = Array::make(n * n, 0.0)
  for j in 0..<n {
    b_dense[j * n + j] = 1.0
  }

  let mut fx = (nlp.eval_f)(x)
  let mut gf = (nlp.grad_f)(x)
  let mut gx = if m_g > 0 { (nlp.eval_g)(x) } else { [] }
  let mut jg = if m_g > 0 { (nlp.jac_g)(x) } else { [] }

  let m_qp = m_g + n
  let l_qp = Array::make(m_qp, 0.0)
  let u_qp = Array::make(m_qp, 0.0)
  fn fill_qp_bounds(
    x_cur : Array[Double],
    g_cur : Array[Double],
    l_out : Array[Double],
    u_out : Array[Double],
  ) -> Unit {
    for i in 0..<m_g {
      l_out[i] = if nlp.l_g[i] <= -@osqp.inf_bound {
        -@osqp.inf_bound
      } else {
        nlp.l_g[i] - g_cur[i]
      }
      u_out[i] = if nlp.u_g[i] >= @osqp.inf_bound {
        @osqp.inf_bound
      } else {
        nlp.u_g[i] - g_cur[i]
      }
    }
    for j in 0..<n {
      l_out[m_g + j] = if nlp.x_min[j] <= -@osqp.inf_bound {
        -@osqp.inf_bound
      } else {
        nlp.x_min[j] - x_cur[j]
      }
      u_out[m_g + j] = if nlp.x_max[j] >= @osqp.inf_bound {
        @osqp.inf_bound
      } else {
        nlp.x_max[j] - x_cur[j]
      }
    }
  }

  fill_qp_bounds(x, gx, l_qp, u_qp)

  // Setup reusable OSQP Workspace ONCE (scaling_iters = 0 keeps coordinate basis
  // invariant across outer BFGS & Jacobian updates!)
  let qp_init_prob = match
    @osqp.QpProblem::new(
      full_upper_csc(n, b_dense),
      gf,
      full_jacobian_box_csc(m_g, n, jg),
      l_qp,
      u_qp,
    ) {
    Ok(pr) => pr
    Err(_) =>
      return {
        status: InvalidProblem("Failed to initialize SQP QP subproblem"),
        x,
        y_g: Array::make(m_g, 0.0),
        y_box: Array::make(n, 0.0),
        obj_val: fx,
        outer_iters: 0,
        total_qp_iters: 0,
        kkt_stationarity: 1.0e30,
        max_feas_violation: 1.0e30,
      }
  }
  let qp_cfg = {
    ..settings.qp_settings,
    scaling_iters: 0,
    check_termination: 10,
  }
  let ws = match @osqp.Workspace::setup(qp_init_prob, settings=qp_cfg) {
    Ok(w) => w
    Err(_) =>
      return {
        status: InvalidProblem("Failed to factorize initial SQP KKT workspace"),
        x,
        y_g: Array::make(m_g, 0.0),
        y_box: Array::make(n, 0.0),
        obj_val: fx,
        outer_iters: 0,
        total_qp_iters: 0,
        kkt_stationarity: 1.0e30,
        max_feas_violation: 1.0e30,
      }
  }

  let y_g = Array::make(m_g, 0.0)
  let y_box = Array::make(n, 0.0)
  let mut mu_merit = 10.0
  let mut total_qp_iters = 0
  let mut outer_done = 0
  let mut status = MaxIterReached

  for outer in 1..<=settings.max_outer_iter {
    outer_done = outer
    fill_qp_bounds(x, gx, l_qp, u_qp)
    let _ = ws.update_pa(
      full_upper_csc(n, b_dense),
      full_jacobian_box_csc(m_g, n, jg),
    )
    let _ = ws.update_q(gf)
    let _ = ws.update_bounds(l_qp, u_qp)
    ws.reset_iterates()

    let qp_sol = ws.solve()
    total_qp_iters = total_qp_iters + qp_sol.info.iter

    let d = Array::make(n, 0.0)
    if qp_sol.info.status == @osqp.Solved ||
      qp_sol.info.status == @osqp.SolvedInaccurate {
      for j in 0..<n {
        d[j] = qp_sol.x[j]
        y_box[j] = qp_sol.y[m_g + j]
      }
      for i in 0..<m_g {
        y_g[i] = qp_sol.y[i]
      }
    } else {
      // Feasibility restoration fallback: steepest descent on 0.5 * ||viol(x)||_2^2
      for j in 0..<n {
        let mut grad_v = 0.0
        for i in 0..<m_g {
          if nlp.l_g[i] > -@osqp.inf_bound && gx[i] < nlp.l_g[i] {
            grad_v = grad_v + (gx[i] - nlp.l_g[i]) * jg[i * n + j]
          } else if nlp.u_g[i] < @osqp.inf_bound && gx[i] > nlp.u_g[i] {
            grad_v = grad_v + (gx[i] - nlp.u_g[i]) * jg[i * n + j]
          }
        }
        d[j] = -grad_v
      }
    }

    // Check nonlinear KKT optimality at current iterate (x, y_g, y_box)
    let (v_l1, v_inf) = constraint_violations(nlp, x, gx)
    let gl_cur = lagrangian_grad(n, m_g, gf, jg, y_g, y_box)
    let mut stat_inf = 0.0
    let mut d_inf = 0.0
    for j in 0..<n {
      if gl_cur[j].abs() > stat_inf {
        stat_inf = gl_cur[j].abs()
      }
      if d[j].abs() > d_inf {
        d_inf = d[j].abs()
      }
    }
    if stat_inf <= settings.tol_kkt && v_inf <= settings.tol_feas {
      status = Optimal
      break
    }
    if d_inf <= settings.tol_step && v_inf <= settings.tol_feas {
      status = Optimal
      break
    }

    // Update L1 exact-penalty parameter mu_merit >= 1.2 * ||y||_inf + 1.0
    let mut y_max = 0.0
    for i in 0..<m_g {
      if y_g[i].abs() > y_max {
        y_max = y_g[i].abs()
      }
    }
    for j in 0..<n {
      if y_box[j].abs() > y_max {
        y_max = y_box[j].abs()
      }
    }
    if 1.2 * y_max + 1.0 > mu_merit {
      mu_merit = 1.2 * y_max + 1.0
    }

    // Armijo backtracking on phi(x) = f(x) + mu_merit * ||viol(x)||_1
    let phi_0 = fx + mu_merit * v_l1
    let mut gf_dot_d = 0.0
    let mut d_norm2 = 0.0
    for j in 0..<n {
      gf_dot_d = gf_dot_d + gf[j] * d[j]
      d_norm2 = d_norm2 + d[j] * d[j]
    }
    let dir_deriv = gf_dot_d - mu_merit * v_l1
    let slope = if dir_deriv < -1.0e-8 * d_norm2 {
      dir_deriv
    } else {
      -1.0e-8 * d_norm2
    }

    let mut alpha = 1.0
    let mut ls_ok = false
    let x_cand = Array::make(n, 0.0)
    let mut fx_next = fx
    let mut gx_next = gx
    for _ls in 0..<settings.max_ls_steps {
      for j in 0..<n {
        x_cand[j] = x[j] + alpha * d[j]
      }
      let f_try = (nlp.eval_f)(x_cand)
      let g_try = if m_g > 0 { (nlp.eval_g)(x_cand) } else { [] }
      let (v_try_l1, _) = constraint_violations(nlp, x_cand, g_try)
      let phi_try = f_try + mu_merit * v_try_l1
      if phi_try <= phi_0 + settings.armijo_c1 * alpha * slope {
        fx_next = f_try
        gx_next = g_try
        ls_ok = true
        break
      }
      alpha = alpha * 0.5
    }

    if !ls_ok {
      status = LineSearchStalled
      break
    }

    // Evaluate new gradients and perform Powell's Damped BFGS update on B
    let s_vec = Array::make(n, 0.0)
    for j in 0..<n {
      s_vec[j] = x_cand[j] - x[j]
      x[j] = x_cand[j]
    }
    fx = fx_next
    gx = gx_next
    let gf_next = (nlp.grad_f)(x)
    let jg_next = if m_g > 0 { (nlp.jac_g)(x) } else { [] }

    let gl_old_at_new_mult = lagrangian_grad(n, m_g, gf, jg, y_g, y_box)
    let gl_new_at_new_mult = lagrangian_grad(
      n, m_g, gf_next, jg_next, y_g, y_box,
    )
    let y_lag = Array::make(n, 0.0)
    for j in 0..<n {
      y_lag[j] = gl_new_at_new_mult[j] - gl_old_at_new_mult[j]
    }

    // q_B = B * s
    let qb = Array::make(n, 0.0)
    let mut s_qb = 0.0
    let mut s_yl = 0.0
    for i in 0..<n {
      let mut acc = 0.0
      for j in 0..<n {
        acc = acc + b_dense[i * n + j] * s_vec[j]
      }
      qb[i] = acc
      s_qb = s_qb + s_vec[i] * acc
      s_yl = s_yl + s_vec[i] * y_lag[i]
    }

    if s_qb > 1.0e-14 {
      let theta = if s_yl >= 0.2 * s_qb {
        1.0
      } else {
        0.8 * s_qb / (s_qb - s_yl)
      }
      let r_vec = Array::make(n, 0.0)
      let mut s_r = 0.0
      for i in 0..<n {
        r_vec[i] = theta * y_lag[i] + (1.0 - theta) * qb[i]
        s_r = s_r + s_vec[i] * r_vec[i]
      }
      if s_r > 1.0e-14 {
        for i in 0..<n {
          for j in 0..<n {
            b_dense[i * n + j] = b_dense[i * n + j] -
              qb[i] * qb[j] / s_qb +
              r_vec[i] * r_vec[j] / s_r
          }
        }
      }
    }

    gf = gf_next
    jg = jg_next
  }

  // Final optimality refresh at exit
  let (_, v_final) = constraint_violations(nlp, x, gx)
  let gl_final = lagrangian_grad(n, m_g, gf, jg, y_g, y_box)
  let mut stat_final = 0.0
  for j in 0..<n {
    if gl_final[j].abs() > stat_final {
      stat_final = gl_final[j].abs()
    }
  }
  if stat_final <= settings.tol_kkt && v_final <= settings.tol_feas {
    status = Optimal
  }

  {
    status,
    x,
    y_g,
    y_box,
    obj_val: fx,
    outer_iters: outer_done,
    total_qp_iters,
    kkt_stationarity: stat_final,
    max_feas_violation: v_final,
  }
}
