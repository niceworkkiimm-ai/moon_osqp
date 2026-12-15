///|
test "SQP solves constrained nonlinear Rosenbrock on disk x0^2 + x1^2 <= 1.5" {
  // Minimize (1 - x0)^2 + 100 * (x1 - x0^2)^2 subject to x0^2 + x1^2 <= 1.5
  // Note: unconstrained minimum (1, 1) has 1^2 + 1^2 = 2.0 > 1.5, so the
  // nonlinear disk boundary x0^2 + x1^2 == 1.5 is strictly active!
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
    [1.5],
  )
  let res = @sqp.solve_sqp(nlp, [-0.5, 0.5])
  assert_eq(res.status, @sqp.Optimal)
  // Active boundary x0^2 + x1^2 == 1.5 (~0.9052^2 + 0.8251^2 = 1.5)
  let r2 = res.x[0] * res.x[0] + res.x[1] * res.x[1]
  assert_true((r2 - 1.5).abs() < 1.0e-5)
  assert_true(res.kkt_stationarity < 1.0e-5)
  assert_true(res.max_feas_violation < 1.0e-6)
}

///|
test "SQP solves classic Hock-Schittkowski HS71 nonlinear benchmark accurately" {
  // HS71 benchmark:
  // min x0 * x3 * (x0 + x1 + x2) + x2
  // s.t. g0(x) = x0 * x1 * x2 * x3 >= 25.0
  //      g1(x) = x0^2 + x1^2 + x2^2 + x3^2 == 40.0
  //      1.0 <= x_i <= 5.0
  // Reference global optimum:
  //   x* = [1.0, 4.74299964, 3.82114998, 1.37940829], f* = 17.0140173
  let nlp = @sqp.NonlinearProblem::with_central_diff(
    4,
    2,
    fn(x) { x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2] },
    fn(x) {
      [
        x[0] * x[1] * x[2] * x[3],
        x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3],
      ]
    },
    [25.0, 40.0],
    [@osqp.inf_bound, 40.0],
    x_min=[1.0, 1.0, 1.0, 1.0],
    x_max=[5.0, 5.0, 5.0, 5.0],
  )
  let res = @sqp.solve_sqp(nlp, [1.0, 5.0, 5.0, 1.0])
  assert_eq(res.status, @sqp.Optimal)
  assert_true((res.x[0] - 1.0).abs() < 1.0e-4)
  assert_true((res.x[1] - 4.74299964).abs() < 1.0e-4)
  assert_true((res.x[2] - 3.82114998).abs() < 1.0e-4)
  assert_true((res.x[3] - 1.37940829).abs() < 1.0e-4)
  assert_true((res.obj_val - 17.0140173).abs() < 1.0e-4)
}
