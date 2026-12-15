///|
fn num_json(v : Double) -> String {
  if v != v {
    "0.0"
  } else if v >= @osqp.inf_bound {
    "1.0e20"
  } else if v <= -@osqp.inf_bound {
    "-1.0e20"
  } else {
    "\{v}"
  }
}

///|
fn write_f64_list(sb : StringBuilder, xs : Array[Double]) -> Unit {
  sb.write_char('[')
  for i in 0..<xs.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string(num_json(xs[i]))
  }
  sb.write_char(']')
}

///|
fn write_int_list(sb : StringBuilder, xs : Array[Int32]) -> Unit {
  sb.write_char('[')
  for i in 0..<xs.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("\{xs[i]}")
  }
  sb.write_char(']')
}

///|
fn write_str_list(sb : StringBuilder, xs : Array[String]) -> Unit {
  sb.write_char('[')
  for i in 0..<xs.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_char('"')
    sb.write_string(xs[i])
    sb.write_char('"')
  }
  sb.write_char(']')
}

///|
/// Browser playground entrypoint 1: Run warm-started vs cold-started closed-loop
/// Double-Integrator receding-horizon MPC and return full trajectory telemetry JSON.
#export_name("solve_mpc_playground")
pub fn solve_mpc_playground(
  target_pos : Double,
  horizon : Int32,
  u_limit : Double,
  du_limit : Double,
  q_pos : Double,
  r_weight : Double,
) -> String {
  let h = if horizon < 4 { 4 } else if horizon > 30 { 30 } else { horizon }
  let u_max = if u_limit < 0.2 { 0.2 } else { u_limit }
  let du_max = if du_limit < 0.1 { 0.1 } else { du_limit }
  let qp = if q_pos < 0.5 { 0.5 } else { q_pos }
  let rw = if r_weight < 0.01 { 0.01 } else { r_weight }

  let model = @mpc.LtiModel::double_integrator(0.2)
  let cfg : @mpc.MpcConfig = {
    horizon: h,
    q_diag: [qp, 1.5],
    qf_diag: [qp * 2.5, 4.0],
    r_diag: [rw],
    rd_diag: [rw * 1.5],
    x_min: [-8.0, -3.5],
    x_max: [8.0, 3.5],
    u_min: [-u_max],
    u_max: [u_max],
    du_min: [-du_max],
    du_max: [du_max],
  }
  let mpc_settings = { ..@osqp.Settings::default(), check_termination: 5, }
  let steps = 32
  let x_init = [-3.0, 0.0]
  let x_ref = [target_pos, 0.0]

  let ctrl_warm = match
    @mpc.MpcController::new(model, cfg, settings=mpc_settings) {
    Ok(c) => c
    Err(_) => return "{\"ok\": false}"
  }
  let ctrl_cold = match
    @mpc.MpcController::new(model, cfg, settings=mpc_settings) {
    Ok(c) => c
    Err(_) => return "{\"ok\": false}"
  }

  let mut x_cur = x_init.copy()
  let mut u_prev = [0.0]
  let pos_arr : Array[Double] = [x_cur[0]]
  let vel_arr : Array[Double] = [x_cur[1]]
  let u_arr : Array[Double] = []
  let warm_iters : Array[Int32] = []
  let cold_iters : Array[Int32] = []
  let mut sum_warm = 0
  let mut sum_cold = 0
  let mut all_valid = true

  for _t in 0..<steps {
    let rw_step = match
      ctrl_warm.step(x_cur, x_ref, u_prev, use_warm_start=true) {
      Ok(r) => r
      Err(_) => return "{\"ok\": false}"
    }
    let rc_step = match
      ctrl_cold.step(x_cur, x_ref, u_prev, use_warm_start=false) {
      Ok(r) => r
      Err(_) => return "{\"ok\": false}"
    }
    warm_iters.push(rw_step.iter)
    cold_iters.push(rc_step.iter)
    sum_warm = sum_warm + rw_step.iter
    sum_cold = sum_cold + rc_step.iter
    if !rw_step.kkt_valid {
      all_valid = false
    }
    u_prev = rw_step.u0
    u_arr.push(u_prev[0])
    x_cur = model.step_dynamics(x_cur, u_prev)
    pos_arr.push(x_cur[0])
    vel_arr.push(x_cur[1])
  }

  let end_err = if (x_cur[0] - target_pos).abs() > x_cur[1].abs() {
    (x_cur[0] - target_pos).abs()
  } else {
    x_cur[1].abs()
  }

  let sb = StringBuilder()
  sb.write_string("{\"ok\": true, \"pos\": ")
  write_f64_list(sb, pos_arr)
  sb.write_string(", \"vel\": ")
  write_f64_list(sb, vel_arr)
  sb.write_string(", \"u\": ")
  write_f64_list(sb, u_arr)
  sb.write_string(", \"warm_iters\": ")
  write_int_list(sb, warm_iters)
  sb.write_string(", \"cold_iters\": ")
  write_int_list(sb, cold_iters)
  sb.write_string(", \"total_warm\": \{sum_warm}, \"total_cold\": \{sum_cold}")
  sb.write_string(", \"end_error\": \{num_json(end_err)}")
  sb.write_string(", \"all_kkt_valid\": \{all_valid}}")
  sb.to_string()
}

///|
/// Browser playground entrypoint 2: Sweep 16 risk-aversion points along the
/// Markowitz + L1-turnover + sector-capped Pareto efficient frontier.
#export_name("solve_portfolio_playground")
pub fn solve_portfolio_playground(
  turnover_penalty : Double,
  tech_cap : Double,
  max_single : Double,
  corr_scale : Double,
) -> String {
  let c_scale = if corr_scale < 0.0 {
    0.0
  } else if corr_scale > 1.5 {
    1.5
  } else {
    corr_scale
  }
  let cap = if tech_cap < 0.25 {
    0.25
  } else if tech_cap > 1.0 {
    1.0
  } else {
    tech_cap
  }
  let w_hi = if max_single < 0.22 {
    0.22
  } else if max_single > 1.0 {
    1.0
  } else {
    max_single
  }
  let t_pen = if turnover_penalty < 0.0 { 0.0 } else { turnover_penalty }

  let mu = [0.20, 0.15, 0.11, 0.08, 0.04]
  let base_cov = [
    0.095, 0.032, 0.016, 0.008, 0.001, 0.032, 0.062, 0.014, 0.006, 0.001, 0.016,
    0.014, 0.034, 0.008, 0.002, 0.008, 0.006, 0.008, 0.020, 0.002, 0.001, 0.001,
    0.002, 0.002, 0.004,
  ]
  let cov = Array::make(25, 0.0)
  for i in 0..<5 {
    for j in 0..<5 {
      cov[i * 5 + j] = if i == j {
        base_cov[i * 5 + j]
      } else {
        base_cov[i * 5 + j] * c_scale
      }
    }
  }
  let gammas = [
    0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5, 9.0, 12.5, 17.0, 23.0, 31.0, 42.0,
  ]
  let w_prev = [0.2, 0.2, 0.2, 0.2, 0.2]
  let sectors : Array[@portfolio.SectorConstraint] = [
    { name: "AI & Cloud", assets: [0, 1], min_weight: 0.0, max_weight: cap, },
  ]

  let sb = StringBuilder()
  sb.write_string(
    "{\"ok\": true, \"assets\": [\"AI Compute\", \"Cloud Infra\", \"Robotics\", \"Clean Energy\", \"Short Bonds\"], \"points\": [",
  )
  for idx in 0..<gammas.length() {
    let g = gammas[idx]
    let alloc = match
      @portfolio.optimize_portfolio({
        mu,
        cov,
        gamma: g,
        w_prev,
        turnover_penalty: t_pen,
        w_min: [0.0, 0.0, 0.0, 0.0, 0.0],
        w_max: [w_hi, w_hi, w_hi, w_hi, w_hi],
        budget: 1.0,
        sectors,
      }) {
      Ok(a) => a
      Err(_) => return "{\"ok\": false}"
    }
    if idx > 0 {
      sb.write_string(", ")
    }
    sb.write_string("{\"gamma\": \{num_json(g)}")
    sb.write_string(", \"ret\": \{num_json(alloc.expected_return)}")
    sb.write_string(", \"vol\": \{num_json(alloc.volatility)}")
    sb.write_string(", \"turnover\": \{num_json(alloc.l1_turnover)}")
    sb.write_string(", \"eff_n\": \{num_json(alloc.effective_n_assets)}")
    sb.write_string(", \"kkt_valid\": \{alloc.kkt_valid}")
    sb.write_string(", \"weights\": ")
    write_f64_list(sb, alloc.weights)
    sb.write_char('}')
  }
  sb.write_string("]}")
  sb.to_string()
}

///|
/// Browser playground entrypoint 3: Parse and solve an interactive Maros-Meszaros
/// `.qps` / `.mps` model string and audit its KKT or Farkas certificate.
#export_name("solve_qps_playground")
pub fn solve_qps_playground(
  qps_text : String,
  high_acc : Bool,
  polish : Bool,
) -> String {
  let doc = match @io.parse_qps(qps_text) {
    Ok(d) => d
    Err(err) => {
      let msg = match err {
        @io.InvalidSectionLine(ln, _) => "Invalid QPS line at line \{ln}"
        @io.UnknownRow(ln, r) => "Unknown row '\{r}' (line \{ln})"
        @io.UnknownVariable(ln, v) => "Unknown variable '\{v}' (line \{ln})"
        @io.InvalidNumber(ln, tok) => "Invalid number '\{tok}' at line \{ln}"
        @io.MissingEndata => "Missing ENDATA marker at end of QPS document"
        @io.ProblemInvalid(_) => "Invalid or non-PSD QP matrices in QPS input"
      }
      return "{\"ok\": false, \"error\": \"\{msg}\"}"
    }
  }
  let base_cfg = if high_acc {
    @osqp.Settings::high_accuracy()
  } else {
    @osqp.Settings::default()
  }
  let cfg = { ..base_cfg, polish, }
  let ws = match @osqp.Workspace::setup(doc.problem, settings=cfg) {
    Ok(w) => w
    Err(_) =>
      return "{\"ok\": false, \"error\": \"Failed to factorize KKT matrix\"}"
  }
  let sol = ws.solve()
  let sb = StringBuilder()
  sb.write_string("{\"ok\": true")
  sb.write_string(", \"name\": \"\{doc.name}\"")
  sb.write_string(", \"var_names\": ")
  write_str_list(sb, doc.var_names)
  sb.write_string(", \"status\": \"\{@io.status_to_string(sol.info.status)}\"")
  sb.write_string(", \"iter\": \{sol.info.iter}")
  sb.write_string(", \"polished\": \{sol.info.polished}")
  sb.write_string(
    ", \"obj_val\": \{num_json(sol.info.obj_val + doc.obj_offset)}",
  )
  sb.write_string(", \"pri_res\": \{num_json(sol.info.pri_res)}")
  sb.write_string(", \"dua_res\": \{num_json(sol.info.dua_res)}")
  sb.write_string(", \"x\": ")
  write_f64_list(sb, sol.x)
  sb.write_string(", \"y\": ")
  write_f64_list(sb, sol.y)

  if sol.info.status == @osqp.Solved ||
    sol.info.status == @osqp.SolvedInaccurate {
    let audit = @osqp.verify_kkt(doc.problem, sol.x, sol.y, tol=1.0e-3)
    sb.write_string(", \"kkt_valid\": \{audit.valid}")
    sb.write_string(
      ", \"stationarity\": \{num_json(audit.stationarity_residual)}",
    )
    sb.write_string(", \"duality_gap\": \{num_json(audit.duality_gap)}")
  } else {
    match sol.certificate {
      Some(@osqp.PrimalCertificate(dy)) => {
        let rep = @osqp.verify_primal_certificate(doc.problem, dy, tol=1.0e-3)
        sb.write_string(", \"cert_kind\": \"primal_infeasible\"")
        sb.write_string(", \"cert_valid\": \{rep.valid}")
        sb.write_string(
          ", \"cert_margin\": \{num_json(rep.directional_margin)}",
        )
        sb.write_string(", \"certificate\": ")
        write_f64_list(sb, dy)
      }
      Some(@osqp.DualCertificate(dx)) => {
        let rep = @osqp.verify_dual_certificate(doc.problem, dx, tol=1.0e-3)
        sb.write_string(", \"cert_kind\": \"dual_infeasible\"")
        sb.write_string(", \"cert_valid\": \{rep.valid}")
        sb.write_string(
          ", \"cert_margin\": \{num_json(rep.directional_margin)}",
        )
        sb.write_string(", \"certificate\": ")
        write_f64_list(sb, dx)
      }
      None => ()
    }
  }
  sb.write_char('}')
  sb.to_string()
}

///|
/// Browser playground entrypoint 4: Solve nonlinear disk-constrained Rosenbrock
/// `(1 - x0)^2 + 100 (x1 - x0^2)^2` subject to `x0^2 + x1^2 <= radius_sq`
/// via Powell Damped-BFGS SQP, capturing the full outer-iteration trajectory path.
#export_name("solve_sqp_rosenbrock_playground")
pub fn solve_sqp_rosenbrock_playground(
  radius_sq : Double,
  x0_start : Double,
  x1_start : Double,
) -> String {
  let r2 = if radius_sq < 0.25 {
    0.25
  } else if radius_sq > 3.0 {
    3.0
  } else {
    radius_sq
  }
  let nlp = @sqp.NonlinearProblem::with_central_diff(
    2,
    1,
    fn(x) {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      a * a + 100.0 * b * b
    },
    fn(x) { [x[0] * x[0] + x[1] * x[1]] },
    [-@osqp.inf_bound],
    [r2],
  )

  // Capture intermediate outer SQP trajectory snapshots k = 1, 2, ..., converged
  let path_x0 : Array[Double] = [x0_start]
  let path_x1 : Array[Double] = [x1_start]
  for max_k in 1..<=45 {
    let step_res = @sqp.solve_sqp(nlp, [x0_start, x1_start], settings={
      ..@sqp.SqpSettings::default(),
      max_outer_iter: max_k,
    })
    path_x0.push(step_res.x[0])
    path_x1.push(step_res.x[1])
    if step_res.status == @sqp.Optimal || step_res.outer_iters < max_k {
      break
    }
  }

  let final_res = @sqp.solve_sqp(nlp, [x0_start, x1_start])
  let sb = StringBuilder()
  sb.write_string("{\"ok\": true")
  sb.write_string(", \"optimal\": \{final_res.status == @sqp.Optimal}")
  sb.write_string(", \"outer_iters\": \{final_res.outer_iters}")
  sb.write_string(", \"total_qp_iters\": \{final_res.total_qp_iters}")
  sb.write_string(", \"obj_val\": \{num_json(final_res.obj_val)}")
  sb.write_string(
    ", \"kkt_stationarity\": \{num_json(final_res.kkt_stationarity)}",
  )
  sb.write_string(
    ", \"max_feas_violation\": \{num_json(final_res.max_feas_violation)}",
  )
  sb.write_string(", \"x\": ")
  write_f64_list(sb, final_res.x)
  sb.write_string(", \"path_x0\": ")
  write_f64_list(sb, path_x0)
  sb.write_string(", \"path_x1\": ")
  write_f64_list(sb, path_x1)
  sb.write_char('}')
  sb.to_string()
}
