///|
/// Linear group/sector weight cap `min_weight <= sum_{i in assets} w_i <= max_weight`.
#derive(Eq, Debug)
pub(all) struct SectorConstraint {
  name : String
  assets : Array[Int32]
  min_weight : Double
  max_weight : Double
}

///|
/// Markowitz mean-variance portfolio specification with `L1` turnover penalty,
/// individual asset box bounds, total budget, and sector exposure caps:
///
/// `minimize  gamma * w^T Sigma w - mu^T w + turnover_penalty * ||w - w_prev||_1`
/// `subject to sum_i w_i == budget, w_min <= w <= w_max, sector caps`
#derive(Eq, Debug)
pub(all) struct PortfolioSpec {
  mu : Array[Double]
  cov : Array[Double]
  gamma : Double
  w_prev : Array[Double]
  turnover_penalty : Double
  w_min : Array[Double]
  w_max : Array[Double]
  budget : Double
  sectors : Array[SectorConstraint]
}

///|
/// Optimal portfolio allocation metrics and KKT verification status.
#derive(Eq, Debug)
pub(all) struct PortfolioAllocation {
  weights : Array[Double]
  expected_return : Double
  variance : Double
  volatility : Double
  l1_turnover : Double
  effective_n_assets : Double
  iter : Int32
  kkt_valid : Bool
}

///|
/// Solve a Markowitz mean-variance & turnover-penalized portfolio allocation QP.
pub fn optimize_portfolio(
  spec : PortfolioSpec,
  settings~ : @osqp.Settings = @osqp.Settings::high_accuracy(),
) -> Result[PortfolioAllocation, @osqp.OsqpError] {
  let n = spec.mu.length()
  if n == 0 ||
    spec.cov.length() != n * n ||
    spec.w_min.length() != n ||
    spec.w_max.length() != n {
    return Err(
      @osqp.InvalidProblemDimension(
        "PortfolioSpec cov (n*n), w_min (n), and w_max (n) must match mu (n)",
      ),
    )
  }
  if spec.gamma < 0.0 || spec.turnover_penalty < 0.0 {
    return Err(
      @osqp.InvalidSettings(
        "Risk aversion gamma and turnover_penalty must be non-negative",
      ),
    )
  }

  let b = @osqp.ProblemBuilder::new()
  let w_vars : Array[@osqp.Var] = []
  for i in 0..<n {
    w_vars.push(
      b.add_var(name="w_\{i}", lower=spec.w_min[i], upper=spec.w_max[i]),
    )
  }

  // Objective: 0.5 * (2 * gamma) * w^T Sigma w - mu^T w
  let p_scale = 2.0 * spec.gamma
  for i in 0..<n {
    b.add_p_entry(w_vars[i], w_vars[i], p_scale * spec.cov[i * n + i])
    for j in (i + 1)..<n {
      let sym_cov = 0.5 * (spec.cov[i * n + j] + spec.cov[j * n + i])
      b.add_p_entry(w_vars[i], w_vars[j], p_scale * sym_cov)
    }
    b.add_linear_cost(w_vars[i], -spec.mu[i])
  }

  // Optional L1 turnover penalty: turnover_penalty * sum_i |w_i - w_prev_i|
  if spec.turnover_penalty > 0.0 && spec.w_prev.length() == n {
    for i in 0..<n {
      let diff = @osqp.LinExpr::from_var(w_vars[i]).add_const(-spec.w_prev[i])
      let _ = b.add_l1_penalty(diff, spec.turnover_penalty)
    }
  }

  // Budget constraint: sum_i w_i == budget
  let _ = b.add_eq(@osqp.LinExpr::sum_vars(w_vars), spec.budget)

  // Sector exposure constraints
  for sec in spec.sectors {
    let sec_vars : Array[@osqp.Var] = []
    for idx in sec.assets {
      if idx >= 0 && idx < n {
        sec_vars.push(w_vars[idx])
      }
    }
    if sec_vars.length() > 0 {
      let _ = b.add_range(
        @osqp.LinExpr::sum_vars(sec_vars),
        sec.min_weight,
        sec.max_weight,
      )
    }
  }

  let (prob, _) = match b.build() {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let ws = match @osqp.Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let sol = ws.solve()
  let audit = @osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-4)

  let weights = Array::make(n, 0.0)
  let mut exp_ret = 0.0
  let mut hhi = 0.0
  let mut turnover = 0.0
  for i in 0..<n {
    let wi = sol.x[w_vars[i].index]
    weights[i] = wi
    exp_ret = exp_ret + spec.mu[i] * wi
    hhi = hhi + wi * wi
    if spec.w_prev.length() == n {
      turnover = turnover + (wi - spec.w_prev[i]).abs()
    }
  }
  let mut variance = 0.0
  for i in 0..<n {
    for j in 0..<n {
      variance = variance + weights[i] * spec.cov[i * n + j] * weights[j]
    }
  }
  if variance < 0.0 {
    variance = 0.0
  }
  let eff_n = if hhi > 1.0e-12 { 1.0 / hhi } else { 0.0 }

  Ok({
    weights,
    expected_return: exp_ret,
    variance,
    volatility: variance.sqrt(),
    l1_turnover: turnover,
    effective_n_assets: eff_n,
    iter: sol.info.iter,
    kkt_valid: audit.valid,
  })
}

///|
/// Trace the Pareto efficient frontier across an ascending array of risk-aversion
/// parameters `gammas` under uniform asset bounds `[w_min_scalar, w_max_scalar]`.
pub fn compute_efficient_frontier(
  mu : Array[Double],
  cov : Array[Double],
  gammas : Array[Double],
  w_min_scalar~ : Double = 0.0,
  w_max_scalar~ : Double = 1.0,
  sectors~ : Array[SectorConstraint] = [],
) -> Result[Array[PortfolioAllocation], @osqp.OsqpError] {
  let n = mu.length()
  let w_min = Array::make(n, w_min_scalar)
  let w_max = Array::make(n, w_max_scalar)
  let frontier : Array[PortfolioAllocation] = []
  for g in gammas {
    let spec : PortfolioSpec = {
      mu,
      cov,
      gamma: g,
      w_prev: [],
      turnover_penalty: 0.0,
      w_min,
      w_max,
      budget: 1.0,
      sectors,
    }
    match optimize_portfolio(spec) {
      Ok(alloc) => frontier.push(alloc)
      Err(e) => return Err(e)
    }
  }
  Ok(frontier)
}
