///|
test "QpProblem validation, Workspace::update_settings, update_bounds type switch, and unconstrained QP" {
  let id2 = @csc.CscMatrix::identity(2)
  // Bound inversion rejected
  assert_true(
    @moon_osqp.QpProblem::new(id2, [0.0, 0.0], id2, [2.0, 0.0], [1.0, 1.0])
    is Err(@moon_osqp.InvalidBoundOrder(0, 2.0, 1.0)),
  )
  // Negative diagonal on P rejected
  let neg_p = @csc.CscMatrix::diagonal([1.0, -0.5])
  assert_true(
    @moon_osqp.QpProblem::new(neg_p, [0.0, 0.0], id2, [0.0, 0.0], [1.0, 1.0])
    is Err(@moon_osqp.NonPositiveSemidefiniteDiagonal(1, -0.5)),
  )

  // Unconstrained 2D SPD QP: min 0.5 * (2 x0^2 + 4 x1^2) - 6 x0 + 8 x1 => x* = [3, -2]
  let p_unc = @csc.CscMatrix::diagonal([2.0, 4.0])
  let a_unc = @csc.CscMatrix::zeros(0, 2)
  let prob_unc = match
    @moon_osqp.QpProblem::new(p_unc, [-6.0, 8.0], a_unc, [], []) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws = match @moon_osqp.Workspace::setup(prob_unc) {
    Ok(w) => w
    Err(_) => panic()
  }
  // Invalid settings rejected
  assert_true(
    ws.update_settings({ ..ws.current_settings(), alpha: 2.5, })
    is Err(@moon_osqp.InvalidSettings(_)),
  )
  match ws.update_settings(@moon_osqp.Settings::high_accuracy()) {
    Ok(_) => ()
    Err(_) => panic()
  }
  let sol_unc = ws.solve()
  assert_eq(sol_unc.info.status, @moon_osqp.Solved)
  assert_true((sol_unc.x[0] - 3.0).abs() < 1.0e-7)
  assert_true((sol_unc.x[1] - -2.0).abs() < 1.0e-7)

  // Bound type switch from inequality [0, 2] to equality [1.5, 1.5] triggers automatic rho refactor
  let prob_sw = match
    @moon_osqp.QpProblem::new(p_unc, [-6.0, 8.0], id2, [0.0, -5.0], [2.0, 5.0]) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws_sw = match @moon_osqp.Workspace::setup(prob_sw) {
    Ok(w) => w
    Err(_) => panic()
  }
  let s1 = ws_sw.solve()
  assert_true((s1.x[0] - 2.0).abs() < 1.0e-6)
  match ws_sw.update_bounds([1.5, -1.0], [1.5, -1.0]) {
    Ok(_) => ()
    Err(_) => panic()
  }
  let s2 = ws_sw.solve()
  assert_true((s2.x[0] - 1.5).abs() < 1.0e-7)
  assert_true((s2.x[1] - -1.0).abs() < 1.0e-7)

  // Online in-place matrix updates: update_p, update_a, update_pa without symbolic rebuild!
  let p_init = match
    @csc.CscMatrix::from_triplets(2, 2, [
      @csc.Triplet::new(0, 0, 4.0),
      @csc.Triplet::new(0, 1, 1.0),
      @csc.Triplet::new(1, 1, 2.0),
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_init = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let prob_dyn = match
    @moon_osqp.QpProblem::new(p_init, [1.0, 1.0], a_init, [1.0, 0.0, 0.0], [
      1.0, 1.0, 1.0,
    ]) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws_dyn = match
    @moon_osqp.Workspace::setup(
      prob_dyn,
      settings=@moon_osqp.Settings::high_accuracy(),
    ) {
    Ok(w) => w
    Err(_) => panic()
  }
  let _ = ws_dyn.solve()

  // Update P -> [2, 0.5; 0.5, 6] and A row 0 -> [2.0, 1.0] (2 x0 + x1 = 1)
  let p_updated = match
    @csc.CscMatrix::from_triplets(
      2,
      2,
      [
        @csc.Triplet::new(0, 0, 2.0),
        @csc.Triplet::new(0, 1, 0.5),
        @csc.Triplet::new(1, 1, 6.0),
      ],
      drop_tol=-1.0,
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_updated = match
    @csc.CscMatrix::from_dense(3, 2, [2.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match ws_dyn.update_pa(p_updated, a_updated) {
    Ok(_) => ()
    Err(_) => panic()
  }
  let sol_dyn = ws_dyn.solve()
  assert_eq(sol_dyn.info.status, @moon_osqp.Solved)
  // Solve fresh from scratch and assert exact agreement + independent KKT validity!
  let fresh = match
    @moon_osqp.solve_qp(
      p_updated,
      [1.0, 1.0],
      a_updated,
      [1.0, 0.0, 0.0],
      [1.0, 1.0, 1.0],
      settings=@moon_osqp.Settings::high_accuracy(),
    ) {
    Ok(s) => s
    Err(_) => panic()
  }
  assert_true((sol_dyn.x[0] - fresh.x[0]).abs() < 1.0e-7)
  assert_true((sol_dyn.x[1] - fresh.x[1]).abs() < 1.0e-7)
  assert_true(
    @moon_osqp.verify_kkt(ws_dyn.problem(), sol_dyn.x, sol_dyn.y, tol=1.0e-6).valid,
  )
}
