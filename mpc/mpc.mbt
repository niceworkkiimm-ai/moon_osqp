///|
/// Discrete-time Linear Time-Invariant (LTI) state-space model:
/// `x_{k+1} = A_d * x_k + B_d * u_k`
/// where `ad` is row-major `nx x nx` and `bd` is row-major `nx x nu`.
#derive(Eq, Debug)
pub(all) struct LtiModel {
  nx : Int32
  nu : Int32
  ad : Array[Double]
  bd : Array[Double]
}

///|
/// Standard 1D position-velocity double integrator `p_{k+1} = p_k + dt * v_k + 0.5 * dt^2 * u_k`,
/// `v_{k+1} = v_k + dt * u_k`.
pub fn LtiModel::double_integrator(dt : Double) -> LtiModel {
  { nx: 2, nu: 1, ad: [1.0, dt, 0.0, 1.0], bd: [0.5 * dt * dt, dt], }
}

///|
/// Forward-Euler / exact ZOH damped mass-spring-damper `m * x'' + c * x' + k * x = u`.
pub fn LtiModel::mass_spring_damper(
  mass : Double,
  k_spring : Double,
  c_damp : Double,
  dt : Double,
) -> LtiModel {
  {
    nx: 2,
    nu: 1,
    ad: [1.0, dt, -(k_spring / mass) * dt, 1.0 - c_damp / mass * dt],
    bd: [0.0, dt / mass],
  }
}

///|
/// Advance `x_next = A_d * x + B_d * u` by one discrete control step.
pub fn LtiModel::step_dynamics(
  self : LtiModel,
  x : Array[Double],
  u : Array[Double],
) -> Array[Double] {
  let x_next = Array::make(self.nx, 0.0)
  for i in 0..<self.nx {
    let mut acc = 0.0
    for j in 0..<self.nx {
      acc = acc + self.ad[i * self.nx + j] * x[j]
    }
    for j in 0..<self.nu {
      acc = acc + self.bd[i * self.nu + j] * u[j]
    }
    x_next[i] = acc
  }
  x_next
}

///|
/// Receding-horizon Linear MPC quadratic weights and box/slew constraints.
#derive(Eq, Debug)
pub(all) struct MpcConfig {
  horizon : Int32
  q_diag : Array[Double]
  qf_diag : Array[Double]
  r_diag : Array[Double]
  rd_diag : Array[Double]
  x_min : Array[Double]
  x_max : Array[Double]
  u_min : Array[Double]
  u_max : Array[Double]
  du_min : Array[Double]
  du_max : Array[Double]
}

///|
/// Result of a single receding-horizon MPC control solve.
#derive(Eq, Debug)
pub(all) struct MpcStepResult {
  u0 : Array[Double]
  x_horizon : Array[Double]
  u_horizon : Array[Double]
  iter : Int32
  obj_val : Double
  status : @osqp.SolveStatus
  kkt_valid : Bool
}

///|
/// Pre-factorized sparse multiple-shooting MPC controller.
///Symbolic KKT analysis and `LDL^T` factorization run ONCE during construction;
/// subsequent `step()` calls update `q` and `(l, u)` in-place with zero refactorization.
pub struct MpcController {
  model : LtiModel
  cfg : MpcConfig
  n_vars : Int32
  n_cons : Int32
  u_offset : Int32
  slew0_row_offset : Int32
  q_buf : Array[Double]
  l_buf : Array[Double]
  u_buf : Array[Double]
  mut last_x_sol : Array[Double]
  mut last_y_sol : Array[Double]
  mut has_previous : Bool
  prob_template : @osqp.QpProblem
  ws : @osqp.Workspace
}

///|
/// Construct and pre-factorize a sparse multiple-shooting `MpcController`.
pub fn MpcController::new(
  model : LtiModel,
  cfg : MpcConfig,
  settings~ : @osqp.Settings = @osqp.Settings::default(),
) -> Result[MpcController, @osqp.OsqpError] {
  let nx = model.nx
  let nu = model.nu
  let h = cfg.horizon
  if nx <= 0 ||
    nu <= 0 ||
    h <= 0 ||
    model.ad.length() != nx * nx ||
    model.bd.length() != nx * nu ||
    cfg.q_diag.length() != nx ||
    cfg.qf_diag.length() != nx ||
    cfg.r_diag.length() != nu ||
    cfg.rd_diag.length() != nu ||
    cfg.x_min.length() != nx ||
    cfg.x_max.length() != nx ||
    cfg.u_min.length() != nu ||
    cfg.u_max.length() != nu ||
    cfg.du_min.length() != nu ||
    cfg.du_max.length() != nu {
    return Err(
      @osqp.InvalidProblemDimension(
        "MpcController dimensions of model and MpcConfig are inconsistent",
      ),
    )
  }

  let u_offset = (h + 1) * nx
  let n_vars = u_offset + h * nu

  // Assemble upper-triangular P for:
  // sum_{k=0}^{h-1} 0.5 x_k^T Q x_k + 0.5 x_h^T Qf x_h
  // + sum_{k=0}^{h-1} 0.5 u_k^T R u_k + sum_{k=0}^{h-1} 0.5 (u_k - u_{k-1})^T Rd (u_k - u_{k-1})
  let p_trips : Array[@csc.Triplet] = []
  for k in 0..<h {
    for i in 0..<nx {
      let idx = k * nx + i
      p_trips.push(@csc.Triplet::new(idx, idx, cfg.q_diag[i]))
    }
  }
  for i in 0..<nx {
    let idx = h * nx + i
    p_trips.push(@csc.Triplet::new(idx, idx, cfg.qf_diag[i]))
  }
  for k in 0..<h {
    for j in 0..<nu {
      let u_kj = u_offset + k * nu + j
      // R + Rd from (u_k - u_{k-1})^2, plus another Rd if k + 1 < h from (u_{k+1} - u_k)^2
      let rd = cfg.rd_diag[j]
      let diag_u = cfg.r_diag[j] + (if k + 1 < h { 2.0 * rd } else { rd })
      p_trips.push(@csc.Triplet::new(u_kj, u_kj, diag_u))
      if k + 1 < h && rd != 0.0 {
        let u_next = u_offset + (k + 1) * nu + j
        p_trips.push(@csc.Triplet::new(u_kj, u_next, -rd))
      }
    }
  }

  // Constraint layout:
  // 1. [0 ..< nx]: x_0 == x_current
  // 2. [nx ..< (h+1)*nx]: -x_{k+1} + A_d x_k + B_d u_k == 0  (k = 0..h-1)
  // 3. [(h+1)*nx ..< (h+1)*nx + h*nx]: x_min <= x_k <= x_max (k = 1..h)
  // 4. [.. + h*nu]: u_min <= u_k <= u_max (k = 0..h-1)
  // 5. [.. + h*nu]:
  //    k = 0: du_min + u_prev <= u_0 <= du_max + u_prev
  //    k >= 1: du_min <= u_k - u_{k-1} <= du_max
  let a_trips : Array[@csc.Triplet] = []
  let l_buf : Array[Double] = []
  let u_buf : Array[Double] = []

  // 1. Initial state x_0
  for i in 0..<nx {
    a_trips.push(@csc.Triplet::new(i, i, 1.0))
    l_buf.push(0.0)
    u_buf.push(0.0)
  }

  // 2. Dynamics equalities
  for k in 0..<h {
    let row_base = (k + 1) * nx
    let xk_col = k * nx
    let xnext_col = (k + 1) * nx
    let uk_col = u_offset + k * nu
    for i in 0..<nx {
      let r = row_base + i
      a_trips.push(@csc.Triplet::new(r, xnext_col + i, -1.0))
      for j in 0..<nx {
        let aij = model.ad[i * nx + j]
        if aij != 0.0 {
          a_trips.push(@csc.Triplet::new(r, xk_col + j, aij))
        }
      }
      for j in 0..<nu {
        let bij = model.bd[i * nu + j]
        if bij != 0.0 {
          a_trips.push(@csc.Triplet::new(r, uk_col + j, bij))
        }
      }
      l_buf.push(0.0)
      u_buf.push(0.0)
    }
  }

  // 3. State safety envelope for x_1 .. x_h
  for k in 1..<=h {
    for i in 0..<nx {
      let r = l_buf.length()
      a_trips.push(@csc.Triplet::new(r, k * nx + i, 1.0))
      l_buf.push(cfg.x_min[i])
      u_buf.push(cfg.x_max[i])
    }
  }

  // 4. Input saturation bounds for u_0 .. u_{h-1}
  for k in 0..<h {
    for j in 0..<nu {
      let r = l_buf.length()
      a_trips.push(@csc.Triplet::new(r, u_offset + k * nu + j, 1.0))
      l_buf.push(cfg.u_min[j])
      u_buf.push(cfg.u_max[j])
    }
  }

  // 5. Input slew-rate bounds
  let slew0_row_offset = l_buf.length()
  for j in 0..<nu {
    let r = l_buf.length()
    a_trips.push(@csc.Triplet::new(r, u_offset + j, 1.0))
    l_buf.push(cfg.du_min[j])
    u_buf.push(cfg.du_max[j])
  }
  for k in 1..<h {
    for j in 0..<nu {
      let r = l_buf.length()
      a_trips.push(@csc.Triplet::new(r, u_offset + k * nu + j, 1.0))
      a_trips.push(@csc.Triplet::new(r, u_offset + (k - 1) * nu + j, -1.0))
      l_buf.push(cfg.du_min[j])
      u_buf.push(cfg.du_max[j])
    }
  }

  let n_cons = l_buf.length()
  let q_buf = Array::make(n_vars, 0.0)

  let p_mat = match @csc.CscMatrix::from_triplets(n_vars, n_vars, p_trips) {
    Ok(m) => m
    Err(_) =>
      return Err(
        @osqp.InvalidProblemDimension("Failed to build MPC sparse P matrix"),
      )
  }
  let a_mat = match @csc.CscMatrix::from_triplets(n_cons, n_vars, a_trips) {
    Ok(m) => m
    Err(_) =>
      return Err(
        @osqp.InvalidProblemDimension("Failed to build MPC sparse A matrix"),
      )
  }
  let prob_template = match
    @osqp.QpProblem::new(p_mat, q_buf, a_mat, l_buf, u_buf) {
    Ok(pr) => pr
    Err(e) => return Err(e)
  }
  let ws = match @osqp.Workspace::setup(prob_template, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }

  Ok({
    model,
    cfg,
    n_vars,
    n_cons,
    u_offset,
    slew0_row_offset,
    q_buf,
    l_buf,
    u_buf,
    last_x_sol: Array::make(n_vars, 0.0),
    last_y_sol: Array::make(n_cons, 0.0),
    has_previous: false,
    prob_template,
    ws,
  })
}

///|
/// Clear warm-start history so the next `step()` executes from a cold start.
pub fn MpcController::reset_warm_start(self : MpcController) -> Unit {
  self.has_previous = false
  self.ws.reset_iterates()
}

///|
/// Solve one receding-horizon MPC control tick given current state `x_current`,
/// target state `x_ref`, and previous control `u_prev`.
pub fn MpcController::step(
  self : MpcController,
  x_current : Array[Double],
  x_ref : Array[Double],
  u_prev : Array[Double],
  use_warm_start~ : Bool = true,
) -> Result[MpcStepResult, @osqp.OsqpError] {
  let nx = self.model.nx
  let nu = self.model.nu
  let h = self.cfg.horizon
  if x_current.length() != nx || x_ref.length() != nx || u_prev.length() != nu {
    return Err(
      @osqp.InvalidProblemDimension(
        "MPC step vector lengths must match (nx, nx, nu)",
      ),
    )
  }

  // Update linear objective q = [-Q x_ref, ..., -Qf x_ref, -Rd u_prev, 0, ...]
  for k in 0..<h {
    for i in 0..<nx {
      self.q_buf[k * nx + i] = -self.cfg.q_diag[i] * x_ref[i]
    }
  }
  for i in 0..<nx {
    self.q_buf[h * nx + i] = -self.cfg.qf_diag[i] * x_ref[i]
  }
  for k in 0..<h {
    for j in 0..<nu {
      self.q_buf[self.u_offset + k * nu + j] = if k == 0 {
        -self.cfg.rd_diag[j] * u_prev[j]
      } else {
        0.0
      }
    }
  }

  // Update initial state x_0 = x_current and first slew bound u_0 - u_prev in [du_min, du_max]
  for i in 0..<nx {
    self.l_buf[i] = x_current[i]
    self.u_buf[i] = x_current[i]
  }
  for j in 0..<nu {
    let r = self.slew0_row_offset + j
    self.l_buf[r] = if self.cfg.du_min[j] <= -@osqp.inf_bound {
      -@osqp.inf_bound
    } else {
      self.cfg.du_min[j] + u_prev[j]
    }
    self.u_buf[r] = if self.cfg.du_max[j] >= @osqp.inf_bound {
      @osqp.inf_bound
    } else {
      self.cfg.du_max[j] + u_prev[j]
    }
  }

  match self.ws.update_q(self.q_buf) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  match self.ws.update_bounds(self.l_buf, self.u_buf) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }

  if use_warm_start && self.has_previous {
    // Shift previous horizon primal AND dual trajectories forward by 1 step!
    let x_shift = Array::make(self.n_vars, 0.0)
    for k in 0..<h {
      for i in 0..<nx {
        x_shift[k * nx + i] = self.last_x_sol[(k + 1) * nx + i]
      }
    }
    for i in 0..<nx {
      x_shift[h * nx + i] = self.last_x_sol[h * nx + i]
    }
    for k in 0..<(h - 1) {
      for j in 0..<nu {
        x_shift[self.u_offset + k * nu + j] = self.last_x_sol[self.u_offset +
          (k + 1) * nu +
          j]
      }
    }
    for j in 0..<nu {
      x_shift[self.u_offset + (h - 1) * nu + j] = self.last_x_sol[self.u_offset +
        (h - 1) * nu +
        j]
    }

    let y_shift = self.last_y_sol.copy()
    // Dynamics rows: [nx ..< (h+1)*nx]
    for k in 0..<(h - 1) {
      for i in 0..<nx {
        y_shift[(k + 1) * nx + i] = self.last_y_sol[(k + 2) * nx + i]
      }
    }
    // State box rows: [(h+1)*nx ..< (h+1)*nx + h*nx]
    let state_box_off = (h + 1) * nx
    for k in 0..<(h - 1) {
      for i in 0..<nx {
        y_shift[state_box_off + k * nx + i] = self.last_y_sol[state_box_off +
          (k + 1) * nx +
          i]
      }
    }
    // Input box rows: [state_box_off + h*nx ..< + h*nu]
    let input_box_off = state_box_off + h * nx
    for k in 0..<(h - 1) {
      for j in 0..<nu {
        y_shift[input_box_off + k * nu + j] = self.last_y_sol[input_box_off +
          (k + 1) * nu +
          j]
      }
    }
    // Slew rows: [slew0_row_offset ..< + h*nu]
    for k in 0..<(h - 1) {
      for j in 0..<nu {
        y_shift[self.slew0_row_offset + k * nu + j] = self.last_y_sol[self.slew0_row_offset +
          (k + 1) * nu +
          j]
      }
    }
    let _ = self.ws.warm_start(x_shift, y_shift)
  } else {
    self.ws.reset_iterates()
  }

  let sol = self.ws.solve()
  self.last_x_sol = sol.x.copy()
  self.last_y_sol = sol.y.copy()
  self.has_previous = true

  let u0 = Array::make(nu, 0.0)
  for j in 0..<nu {
    let mut uj = sol.x[self.u_offset + j]
    if uj < self.cfg.u_min[j] {
      uj = self.cfg.u_min[j]
    }
    if uj > self.cfg.u_max[j] {
      uj = self.cfg.u_max[j]
    }
    u0[j] = uj
  }
  let x_horizon = Array::make((h + 1) * nx, 0.0)
  for idx in 0..<((h + 1) * nx) {
    x_horizon[idx] = sol.x[idx]
  }
  let u_horizon = Array::make(h * nu, 0.0)
  for idx in 0..<(h * nu) {
    u_horizon[idx] = sol.x[self.u_offset + idx]
  }

  // Independent KKT check on current instance
  let cur_prob : @osqp.QpProblem = {
    p: self.prob_template.p,
    q: self.q_buf.copy(),
    a: self.prob_template.a,
    l: self.l_buf.copy(),
    u: self.u_buf.copy(),
  }
  let audit = @osqp.verify_kkt(cur_prob, sol.x, sol.y, tol=1.0e-3)

  Ok({
    u0,
    x_horizon,
    u_horizon,
    iter: sol.info.iter,
    obj_val: sol.info.obj_val,
    status: sol.info.status,
    kkt_valid: audit.valid,
  })
}

///|
/// Summary of a multi-step closed-loop MPC simulation.
#derive(Eq, Debug)
pub(all) struct ClosedLoopReport {
  steps : Int32
  total_iters : Int32
  max_tracking_error_end : Double
  all_kkt_valid : Bool
  state_trace : Array[Array[Double]]
  control_trace : Array[Array[Double]]
}

///|
/// Run a closed-loop receding-horizon MPC simulation for `steps` ticks.
pub fn simulate_closed_loop(
  model : LtiModel,
  cfg : MpcConfig,
  x_init : Array[Double],
  x_ref : Array[Double],
  steps : Int32,
  use_warm_start~ : Bool = true,
  settings~ : @osqp.Settings = {
    ..@osqp.Settings::default(),
    check_termination: 5,
  },
) -> Result[ClosedLoopReport, @osqp.OsqpError] {
  let ctrl = match MpcController::new(model, cfg, settings~) {
    Ok(c) => c
    Err(e) => return Err(e)
  }
  let mut x_cur = x_init.copy()
  let mut u_prev = Array::make(model.nu, 0.0)
  let state_trace : Array[Array[Double]] = [x_cur.copy()]
  let control_trace : Array[Array[Double]] = []
  let mut total_iters = 0
  let mut all_valid = true

  for _t in 0..<steps {
    let step_res = match ctrl.step(x_cur, x_ref, u_prev, use_warm_start~) {
      Ok(r) => r
      Err(e) => return Err(e)
    }
    total_iters = total_iters + step_res.iter
    if !step_res.kkt_valid {
      all_valid = false
    }
    u_prev = step_res.u0
    control_trace.push(u_prev.copy())
    x_cur = model.step_dynamics(x_cur, u_prev)
    state_trace.push(x_cur.copy())
  }

  let mut end_err = 0.0
  for i in 0..<model.nx {
    let d = (x_cur[i] - x_ref[i]).abs()
    if d > end_err {
      end_err = d
    }
  }
  Ok({
    steps,
    total_iters,
    max_tracking_error_end: end_err,
    all_kkt_valid: all_valid,
    state_trace,
    control_trace,
  })
}
