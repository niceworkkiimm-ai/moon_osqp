///|
test "canonical OSQP benchmark QP solves to machine accuracy with polishing and KKT audit" {
  // Classic OSQP documentation QP:
  // minimize 0.5 * x^T [4, 1; 1, 2] x + [1, 1]^T x
  // subject to:
  //   1 <= x_0 + x_1 <= 1
  //   0 <= x_0 <= 0.7
  //   0 <= x_1 <= 0.7
  // Exact analytical solution: x* = [0.3, 0.7], obj* = 1.88
  let p = match @csc.CscMatrix::from_dense(2, 2, [4.0, 1.0, 1.0, 2.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let q = [1.0, 1.0]
  let a = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let l = [1.0, 0.0, 0.0]
  let u = [1.0, 0.7, 0.7]

  let prob = match @moon_osqp.QpProblem::new(p, q, a, l, u) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws = match @moon_osqp.Workspace::setup(prob) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol = ws.solve()
  assert_eq(sol.info.status, @moon_osqp.Solved)
  assert_true(sol.info.polished)
  assert_true((sol.x[0] - 0.3).abs() < 1.0e-8)
  assert_true((sol.x[1] - 0.7).abs() < 1.0e-8)
  assert_true((sol.info.obj_val - 1.88).abs() < 1.0e-8)

  let audit = @moon_osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-6)
  assert_true(audit.valid)
  assert_true(audit.duality_gap < 1.0e-8)
}

///|
test "farkas primal infeasibility detection and independent certificate audit" {
  // Contradictory constraints:
  // x_0 + x_1 >= 3.0, x_0 <= 1.0, x_1 <= 1.0 => impossible!
  let sol_res = @moon_osqp.solve_dense_qp(
    2,
    3,
    [2.0, 0.0, 0.0, 2.0],
    [1.0, -1.0],
    [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
    [3.0, -@moon_osqp.inf_bound, -@moon_osqp.inf_bound],
    [@moon_osqp.inf_bound, 1.0, 1.0],
  )
  let sol = match sol_res {
    Ok(s) => s
    Err(_) => panic()
  }
  assert_true(
    sol.info.status == @moon_osqp.PrimalInfeasible ||
    sol.info.status == @moon_osqp.PrimalInfeasibleInaccurate,
  )
  let dy = match sol.certificate {
    Some(@moon_osqp.PrimalCertificate(cert)) => cert
    _ => panic()
  }
  let p = match @csc.CscMatrix::from_dense(2, 2, [2.0, 0.0, 0.0, 2.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let prob = match
    @moon_osqp.QpProblem::new(
      p,
      [1.0, -1.0],
      a,
      [3.0, -@moon_osqp.inf_bound, -@moon_osqp.inf_bound],
      [@moon_osqp.inf_bound, 1.0, 1.0],
    ) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let report = @moon_osqp.verify_primal_certificate(prob, dy, tol=1.0e-3)
  assert_true(report.valid)
}

///|
test "farkas dual infeasibility (unbounded LP/QP) detection and recession ray audit" {
  // minimize 0.5 * x_0^2 - 2.0 * x_1
  // subject to x_0 >= 0, x_1 >= 0 (unbounded as x_1 -> +infinity!)
  let p = match @csc.CscMatrix::from_dense(2, 2, [1.0, 0.0, 0.0, 0.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a = @csc.CscMatrix::identity(2)
  let prob = match
    @moon_osqp.QpProblem::new(p, [0.0, -2.0], a, [0.0, 0.0], [
      @moon_osqp.inf_bound, @moon_osqp.inf_bound,
    ]) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws = match @moon_osqp.Workspace::setup(prob) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol = ws.solve()
  assert_true(
    sol.info.status == @moon_osqp.DualInfeasible ||
    sol.info.status == @moon_osqp.DualInfeasibleInaccurate,
  )
  let dx = match sol.certificate {
    Some(@moon_osqp.DualCertificate(ray)) => ray
    _ => panic()
  }
  let report = @moon_osqp.verify_dual_certificate(prob, dx, tol=1.0e-3)
  assert_true(report.valid)
}

///|
test "ill-conditioned scaled QP and zero-refactorization warm-start updates" {
  // Condition ratio 10^6 across diagonal entries
  let p = match
    @csc.CscMatrix::from_dense(3, 3, [
      1.0e6, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-2,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a = match
    @csc.CscMatrix::from_dense(4, 3, [
      1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let prob = match
    @moon_osqp.QpProblem::new(
      p,
      [-1.0e5, -2.0, -0.05],
      a,
      [1.0, 0.0, 0.0, 0.0],
      [1.0, 10.0, 10.0, 10.0],
    ) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let tight = { ..@moon_osqp.Settings::high_accuracy(), check_termination: 5, }
  let ws = match @moon_osqp.Workspace::setup(prob, settings=tight) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol1 = ws.solve()
  assert_eq(sol1.info.status, @moon_osqp.Solved)
  assert_true(@moon_osqp.verify_kkt(prob, sol1.x, sol1.y, tol=1.0e-5).valid)

  // Perturb q slightly and solve warm-started vs cold-started
  let q2 = [-1.05e5, -1.9, -0.048]
  match ws.update_q(q2) {
    Ok(_) => ()
    Err(_) => panic()
  }
  let sol_warm = ws.solve()
  assert_eq(sol_warm.info.status, @moon_osqp.Solved)

  ws.reset_iterates()
  let sol_cold = ws.solve()
  assert_eq(sol_cold.info.status, @moon_osqp.Solved)
  assert_true(sol_warm.info.iter <= sol_cold.info.iter)
  for j in 0..<3 {
    assert_true((sol_warm.x[j] - sol_cold.x[j]).abs() < 1.0e-6)
  }
}

///|
test "synthetic KKT ground-truth property tests across 15 deterministic random QPs" {
  // Deterministic LCG PRNG for reproducible randomized KKT-constructed QPs
  let mut seed = 133742
  fn next_rand() -> Double {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff
    (seed % 10000).to_double() / 5000.0 - 1.0
  }

  for trial in 0..<15 {
    let n = 4 + trial % 4
    let m = n + 2
    // Build SPD P = R^T R + 0.2 I
    let r_dense = Array::make(n * n, 0.0)
    for i in 0..<(n * n) {
      r_dense[i] = next_rand()
    }
    let p_dense = Array::make(n * n, 0.0)
    for i in 0..<n {
      for j in 0..<n {
        let mut s = if i == j { 0.2 } else { 0.0 }
        for k in 0..<n {
          s = s + r_dense[k * n + i] * r_dense[k * n + j]
        }
        p_dense[i * n + j] = s
      }
    }
    // Random constraint matrix A and ground-truth x_star
    let a_dense = Array::make(m * n, 0.0)
    for i in 0..<(m * n) {
      a_dense[i] = next_rand()
    }
    let x_star = Array::make(n, 0.0)
    for j in 0..<n {
      x_star[j] = next_rand()
    }
    let p = match @csc.CscMatrix::from_dense(n, n, p_dense) {
      Ok(mat) => mat
      Err(_) => panic()
    }
    let a = match @csc.CscMatrix::from_dense(m, n, a_dense) {
      Ok(mat) => mat
      Err(_) => panic()
    }
    let z_star = a.matvec_alloc(x_star)
    let l = Array::make(m, 0.0)
    let u = Array::make(m, 0.0)
    let y_star = Array::make(m, 0.0)
    for i in 0..<m {
      let mode = (i + trial) % 4
      if mode == 0 {
        // Equality active
        l[i] = z_star[i]
        u[i] = z_star[i]
        y_star[i] = next_rand()
      } else if mode == 1 {
        // Upper bound active (y_star > 0)
        l[i] = z_star[i] - 1.5
        u[i] = z_star[i]
        y_star[i] = 0.5 + next_rand().abs()
      } else if mode == 2 {
        // Lower bound active (y_star < 0)
        l[i] = z_star[i]
        u[i] = z_star[i] + 1.5
        y_star[i] = -(0.5 + next_rand().abs())
      } else {
        // Strictly interior inactive (y_star = 0)
        l[i] = z_star[i] - 1.0
        u[i] = z_star[i] + 1.0
        y_star[i] = 0.0
      }
    }
    // Set q = -P x_star - A^T y_star so KKT holds identically at (x_star, y_star)!
    let px = p.matvec_alloc(x_star)
    let aty = a.tmatvec_alloc(y_star)
    let q = Array::make(n, 0.0)
    for j in 0..<n {
      q[j] = -(px[j] + aty[j])
    }

    let prob = match @moon_osqp.QpProblem::new(p, q, a, l, u) {
      Ok(pr) => pr
      Err(_) => panic()
    }
    let ws = match
      @moon_osqp.Workspace::setup(
        prob,
        settings=@moon_osqp.Settings::high_accuracy(),
      ) {
      Ok(w) => w
      Err(_) => panic()
    }
    let sol = ws.solve()
    assert_eq(sol.info.status, @moon_osqp.Solved)
    for j in 0..<n {
      assert_true((sol.x[j] - x_star[j]).abs() < 1.0e-5)
    }
    assert_true(@moon_osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-4).valid)
  }
}
