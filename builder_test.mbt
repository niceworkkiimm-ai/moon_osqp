///|
test "ProblemBuilder solves squared-residual + L1 + Huber epigraph QP accurately" {
  let b = @moon_osqp.ProblemBuilder::new()
  let x0 = b.add_var(name="x0", lower=0.0, upper=0.7)
  let x1 = b.add_var(name="x1", lower=0.0, upper=0.7)

  // Recreate canonical OSQP QP: 0.5 * (4 x0^2 + 2 x0 x1 + 2 x1^2) + x0 + x1
  b.add_p_entry(x0, x0, 4.0)
  b.add_p_entry(x0, x1, 1.0)
  b.add_p_entry(x1, x1, 2.0)
  b.add_linear_cost(x0, 1.0)
  b.add_linear_cost(x1, 1.0)
  let _ = b.add_eq(@moon_osqp.LinExpr::sum_vars([x0, x1]), 1.0)

  let sol = match b.solve() {
    Ok(s) => s
    Err(_) => panic()
  }
  assert_eq(sol.info.status, @moon_osqp.Solved)
  assert_true((sol.x[x0.index] - 0.3).abs() < 1.0e-7)
  assert_true((sol.x[x1.index] - 0.7).abs() < 1.0e-7)
  assert_true((sol.info.obj_val - 1.88).abs() < 1.0e-7)

  // Robust 1D Huber + L1 regression against an outlier [1.0, 1.1, 0.9, 50.0]
  let hb = @moon_osqp.ProblemBuilder::new()
  let mu = hb.add_var(name="mu")
  let samples = [1.0, 1.1, 0.9, 50.0]
  for y in samples {
    let resid = @moon_osqp.LinExpr::from_var(mu).add_const(-y)
    let _ = hb.add_huber_penalty(resid, 0.5)
  }
  let _ = hb.add_l1_penalty(@moon_osqp.LinExpr::from_var(mu), 1.0e-4)
  let hsol = match hb.solve(settings=@moon_osqp.Settings::high_accuracy()) {
    Ok(s) => s
    Err(_) => panic()
  }
  assert_eq(hsol.info.status, @moon_osqp.Solved)
  // Unlike mean (13.25), Huber M-estimator resists the 50.0 outlier and lands at ~1.167!
  let est = hsol.x[mu.index]
  assert_true(est > 0.9 && est < 1.3)
}
