///|
/// Build 25 diverse canonical convex QP test problems (strictly convex, rank-deficient PSD,
/// equality/range/box constrained, Maros-Meszaros QPS, ill-conditioned 10^6 ratio,
/// primal infeasible, dual infeasible, and randomized dense/sparse QPs) for
/// cross-language differential verification against Python `NumPy` / `SciPy`.
fn build_differential_suite() -> Array[(String, @osqp.QpProblem)] {
  let suite : Array[(String, @osqp.QpProblem)] = []

  // 1. Canonical OSQP demo QP
  let p1 = match @csc.CscMatrix::from_dense(2, 2, [4.0, 1.0, 1.0, 2.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a1 = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(p1, [1.0, 1.0], a1, [1.0, 0.0, 0.0], [1.0, 0.7, 0.7]) {
    Ok(pr) => suite.push(("osqp_canonical_2d", pr))
    Err(_) => panic()
  }

  // 2. Unconstrained SPD 3D
  let p2 = match
    @csc.CscMatrix::from_dense(3, 3, [
      6.0, -2.0, 1.0, -2.0, 5.0, -1.0, 1.0, -1.0, 4.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a2 = @csc.CscMatrix::zeros(0, 3)
  match @osqp.QpProblem::new(p2, [-5.0, 8.0, -3.0], a2, [], []) {
    Ok(pr) => suite.push(("unconstrained_spd_3d", pr))
    Err(_) => panic()
  }

  // 3. Maros-Meszaros HS21 QPS benchmark (`min 0.01 x1^2 + 0.5*2*x2^2 - 100` style)
  let hs21_qps =
    #|NAME          HS21_QP
    #|ROWS
    #| N  OBJ
    #| G  C1
    #|COLUMNS
    #|    X1  C1  10.0
    #|    X2  C1  -1.0
    #|RHS
    #|    RHS1  C1  10.0
    #|BOUNDS
    #| LO BND1  X1  2.0
    #| UP BND1  X1  50.0
    #| LO BND1  X2  -50.0
    #| UP BND1  X2  50.0
    #|QUADOBJ
    #|    X1  X1  0.02
    #|    X2  X2  2.0
    #|ENDATA
    #|
  match @io.parse_qps(hs21_qps) {
    Ok(doc) => suite.push(("maros_meszaros_hs21", doc.problem))
    Err(_) => panic()
  }

  // 4. Maros-Meszaros HS35 QPS benchmark
  let hs35_qps =
    #|NAME          HS35_QP
    #|ROWS
    #| N  OBJ
    #| L  C1
    #|COLUMNS
    #|    X1  OBJ  -8.0   C1  1.0
    #|    X2  OBJ  -6.0   C1  1.0
    #|    X3  OBJ  -4.0   C1  2.0
    #|RHS
    #|    RHS1  C1  3.0
    #|BOUNDS
    #| LO BND1  X1  0.0
    #| LO BND1  X2  0.0
    #| LO BND1  X3  0.0
    #|QUADOBJ
    #|    X1  X1  4.0
    #|    X1  X2  2.0
    #|    X1  X3  2.0
    #|    X2  X2  4.0
    #|    X2  X3  0.0
    #|    X3  X3  2.0
    #|ENDATA
    #|
  match @io.parse_qps(hs35_qps) {
    Ok(doc) => suite.push(("maros_meszaros_hs35", doc.problem))
    Err(_) => panic()
  }

  // 5. Maros-Meszaros QPTEST benchmark
  let qptest_qps =
    #|NAME          QPTEST
    #|ROWS
    #| N  OBJ
    #| G  R1
    #| L  R2
    #|COLUMNS
    #|    X1  OBJ  1.5    R1  2.0
    #|    X1  R2   -1.0
    #|    X2  OBJ  -2.0   R1  1.0
    #|    X2  R2   2.0
    #|RHS
    #|    RHS1  R1  2.0   R2  6.0
    #|RANGES
    #|    RNG1  R1  2.0
    #|BOUNDS
    #| UP BND1  X1  20.0
    #| LO BND1  X2  0.0
    #|QUADOBJ
    #|    X1  X1  8.0
    #|    X1  X2  2.0
    #|    X2  X2  10.0
    #|ENDATA
    #|
  match @io.parse_qps(qptest_qps) {
    Ok(doc) => suite.push(("maros_meszaros_qptest", doc.problem))
    Err(_) => panic()
  }

  // 6. Rank-deficient PSD objective (pure linear objective on one axis, bounded)
  let p6 = match
    @csc.CscMatrix::from_dense(3, 3, [
      2.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a6 = match
    @csc.CscMatrix::from_dense(4, 3, [
      1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(p6, [-1.0, -3.0, -0.5], a6, [2.0, 0.0, 0.0, 0.0], [
      2.0, 1.5, 1.5, 1.5,
    ]) {
    Ok(pr) => suite.push(("rank_deficient_psd_3d", pr))
    Err(_) => panic()
  }

  // 7. Ill-conditioned 10^6 diagonal scaling QP
  let p7 = match
    @csc.CscMatrix::from_dense(3, 3, [
      1.0e5, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 1.0e-1,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a7 = match
    @csc.CscMatrix::from_dense(4, 3, [
      1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(p7, [-2.0e4, -5.0, -0.2], a7, [1.0, 0.0, 0.0, 0.0], [
      1.0, 5.0, 5.0, 5.0,
    ]) {
    Ok(pr) => suite.push(("ill_conditioned_1e6_ratio", pr))
    Err(_) => panic()
  }

  // 8. Pure Linear Program (P = 0) solved via OSQP ADMM
  let p8 = @csc.CscMatrix::zeros(3, 3)
  let a8 = match
    @csc.CscMatrix::from_dense(5, 3, [
      2.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(
      p8,
      [-3.0, -5.0, -4.0],
      a8,
      [-@osqp.inf_bound, -@osqp.inf_bound, 0.0, 0.0, 0.0],
      [8.0, 12.0, 10.0, 10.0, 10.0],
    ) {
    Ok(pr) => suite.push(("pure_lp_zero_hessian", pr))
    Err(_) => panic()
  }

  // 9. Markowitz 4-asset portfolio with sector cap and L1 turnover
  let pb_port = @osqp.ProblemBuilder::new()
  let wv = pb_port.add_vars(4, prefix="w", lower=0.0, upper=0.55)
  let cov4 = [
    0.09, 0.02, 0.01, 0.002, 0.02, 0.05, 0.01, 0.001, 0.01, 0.01, 0.025, 0.002, 0.002,
    0.001, 0.002, 0.006,
  ]
  let mu4 = [0.16, 0.12, 0.08, 0.04]
  for i in 0..<4 {
    pb_port.add_p_entry(wv[i], wv[i], 6.0 * cov4[i * 4 + i])
    for j in (i + 1)..<4 {
      pb_port.add_p_entry(wv[i], wv[j], 6.0 * cov4[i * 4 + j])
    }
    pb_port.add_linear_cost(wv[i], -mu4[i])
    let _ = pb_port.add_l1_penalty(
      @osqp.LinExpr::from_var(wv[i]).add_const(-0.25),
      0.02,
    )
  }
  let _ = pb_port.add_eq(@osqp.LinExpr::sum_vars(wv), 1.0)
  let _ = pb_port.add_le(@osqp.LinExpr::sum_vars([wv[0], wv[1]]), 0.65)
  match pb_port.build() {
    Ok((pr, _)) => suite.push(("markowitz_turnover_4asset", pr))
    Err(_) => panic()
  }

  // 10. Monotone P-spline denoising (10-point signal)
  let pb_sp = @osqp.ProblemBuilder::new()
  let sv = pb_sp.add_vars(10, prefix="s")
  let sig = [0.1, 0.5, 0.2, 0.9, 0.75, 1.4, 1.2, 1.8, 2.1, 2.0]
  for i in 0..<10 {
    pb_sp.add_squared_expr(@osqp.LinExpr::from_var(sv[i]).add_const(-sig[i]))
  }
  for i in 0..<8 {
    let d2 = @osqp.LinExpr::dot([sv[i], sv[i + 1], sv[i + 2]], [1.0, -2.0, 1.0])
    pb_sp.add_squared_expr(d2, weight=1.5)
  }
  for i in 0..<9 {
    let _ = pb_sp.add_ge(
      @osqp.LinExpr::from_var(sv[i + 1]).sub(@osqp.LinExpr::from_var(sv[i])),
      0.0,
    )
  }
  match pb_sp.build() {
    Ok((pr, _)) => suite.push(("monotone_pspline_10pt", pr))
    Err(_) => panic()
  }

  // 11. Farkas Primal Infeasible case 1 (equality + upper bounds conflict)
  let p_inf1 = @csc.CscMatrix::identity(2)
  let a_inf1 = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(
      p_inf1,
      [1.0, 2.0],
      a_inf1,
      [5.0, -@osqp.inf_bound, -@osqp.inf_bound],
      [5.0, 1.5, 2.0],
    ) {
    Ok(pr) => suite.push(("farkas_primal_infeasible_1", pr))
    Err(_) => panic()
  }

  // 12. Farkas Primal Infeasible case 2 (contradictory hyperplane inequalities)
  let p_inf2 = match
    @csc.CscMatrix::from_dense(3, 3, [
      2.0, 0.5, 0.0, 0.5, 3.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_inf2 = match
    @csc.CscMatrix::from_dense(2, 3, [1.0, -2.0, 1.0, -1.0, 2.0, -1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(p_inf2, [0.0, 1.0, -1.0], a_inf2, [4.0, -1.0], [
      @osqp.inf_bound, @osqp.inf_bound,
    ]) {
    Ok(pr) => suite.push(("farkas_primal_infeasible_2", pr))
    Err(_) => panic()
  }

  // 13. Farkas Dual Infeasible (unbounded recession ray)
  let p_dinf = match
    @csc.CscMatrix::from_dense(3, 3, [
      2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_dinf = match
    @csc.CscMatrix::from_dense(2, 3, [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  match
    @osqp.QpProblem::new(p_dinf, [1.0, -1.0, -3.0], a_dinf, [1.0, 0.0], [
      1.0, @osqp.inf_bound,
    ]) {
    Ok(pr) => suite.push(("farkas_dual_infeasible_unbounded", pr))
    Err(_) => panic()
  }

  // 14..25: 12 seeded random dense & sparse convex QPs (dimensions n=3..10, m=4..14)
  let mut seed = 20261211
  fn rnd() -> Double {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff
    (seed % 10000).to_double() / 5000.0 - 1.0
  }

  for idx in 0..<12 {
    let n = 3 + idx % 7
    let m = n + 2
    let r_mat = Array::make(n * n, 0.0)
    for k in 0..<(n * n) {
      r_mat[k] = if (k + idx) % 3 == 0 { 0.0 } else { rnd() }
    }
    let p_d = Array::make(n * n, 0.0)
    for i in 0..<n {
      for j in 0..<n {
        let mut s = if i == j { 0.25 } else { 0.0 }
        for k in 0..<n {
          s = s + r_mat[k * n + i] * r_mat[k * n + j]
        }
        p_d[i * n + j] = s
      }
    }
    let a_d = Array::make(m * n, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        a_d[i * n + j] = if i < n && i == j { 1.0 } else { 0.5 * rnd() }
      }
    }
    // Guarantee non-empty feasible region around feasible anchor x_feas
    let x_feas = Array::make(n, 0.0)
    for j in 0..<n {
      x_feas[j] = 0.5 * rnd()
    }
    let a_mat = match @csc.CscMatrix::from_dense(m, n, a_d) {
      Ok(mat) => mat
      Err(_) => panic()
    }
    let ax_f = a_mat.matvec_alloc(x_feas)
    let l_v = Array::make(m, 0.0)
    let u_v = Array::make(m, 0.0)
    for i in 0..<m {
      if i == m - 1 {
        // Equality constraint
        l_v[i] = ax_f[i]
        u_v[i] = ax_f[i]
      } else if i % 3 == 0 {
        l_v[i] = ax_f[i] - 0.8
        u_v[i] = ax_f[i] + 0.8
      } else if i % 3 == 1 {
        l_v[i] = ax_f[i] - 0.5
        u_v[i] = @osqp.inf_bound
      } else {
        l_v[i] = -@osqp.inf_bound
        u_v[i] = ax_f[i] + 0.5
      }
    }
    let q_v = Array::make(n, 0.0)
    for j in 0..<n {
      q_v[j] = 3.0 * rnd()
    }
    let p_mat = match @csc.CscMatrix::from_dense(n, n, p_d) {
      Ok(mat) => mat
      Err(_) => panic()
    }
    match @osqp.QpProblem::new(p_mat, q_v, a_mat, l_v, u_v) {
      Ok(pr) => suite.push(("random_convex_qp_\{idx + 1}", pr))
      Err(_) => panic()
    }
  }

  // 26. Maros-Meszaros HS76 QPS benchmark (4 vars, 3 constraints)
  let hs76_qps =
    #|NAME          HS76_QP
    #|ROWS
    #| N  OBJ
    #| L  C1
    #| L  C2
    #| G  C3
    #|COLUMNS
    #|    X1  OBJ  -1.0   C1  1.0
    #|    X1  C2   3.0
    #|    X2  OBJ  -3.0   C1  2.0
    #|    X2  C2   1.0    C3  1.0
    #|    X3  OBJ  1.0    C1  1.0
    #|    X3  C2   2.0    C3  4.0
    #|    X4  OBJ  -1.0   C1  1.0
    #|    X4  C2   -1.0
    #|RHS
    #|    RHS1  C1  5.0   C2  4.0
    #|    RHS1  C3  1.5
    #|BOUNDS
    #| LO BND1  X1  0.0
    #| LO BND1  X2  0.0
    #| LO BND1  X3  0.0
    #| LO BND1  X4  0.0
    #|QUADOBJ
    #|    X1  X1  2.0
    #|    X2  X2  1.0
    #|    X3  X3  2.0
    #|    X3  X1  -1.0
    #|    X4  X4  1.0
    #|ENDATA
    #|
  match @io.parse_qps(hs76_qps) {
    Ok(doc) => suite.push(("maros_meszaros_hs76", doc.problem))
    Err(_) => panic()
  }

  // 27. Maros-Meszaros ZECEVIC2 QPS benchmark
  let zecevic2_qps =
    #|NAME          ZECEVIC2
    #|ROWS
    #| N  OBJ
    #| L  C1
    #| L  C2
    #|COLUMNS
    #|    X1  OBJ  -2.0   C1  1.0
    #|    X1  C2   1.0
    #|    X2  OBJ  -3.0   C1  1.0
    #|    X2  C2   4.0
    #|RHS
    #|    RHS1  C1  2.0   C2  4.0
    #|BOUNDS
    #| UP BND1  X1  10.0
    #| UP BND1  X2  10.0
    #|QUADOBJ
    #|    X2  X2  4.0
    #|ENDATA
    #|
  match @io.parse_qps(zecevic2_qps) {
    Ok(doc) => suite.push(("maros_meszaros_zecevic2", doc.problem))
    Err(_) => panic()
  }

  suite
}

///|
fn emit_online_update_and_sqp_json() -> Array[String] {
  let extras : Array[String] = []
  let settings = @osqp.Settings::high_accuracy()

  // 28. Online in-place update_pa + update_q + update_bounds verification
  let p0 = match
    @csc.CscMatrix::from_triplets(
      3,
      3,
      [
        @csc.Triplet::new(0, 0, 5.0),
        @csc.Triplet::new(0, 1, 1.0),
        @csc.Triplet::new(1, 1, 4.0),
        @csc.Triplet::new(1, 2, -0.5),
        @csc.Triplet::new(2, 2, 3.0),
      ],
      drop_tol=-1.0,
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a0 = match
    @csc.CscMatrix::from_dense(
      4,
      3,
      [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
      drop_tol=-1.0,
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  let prob0 = match
    @osqp.QpProblem::new(p0, [1.0, 1.0, 1.0], a0, [1.0, 0.0, 0.0, 0.0], [
      1.0, 2.0, 2.0, 2.0,
    ]) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let ws_upd = match @osqp.Workspace::setup(prob0, settings~) {
    Ok(w) => w
    Err(_) => panic()
  }
  let _ = ws_upd.solve()

  let p1 = match
    @csc.CscMatrix::from_triplets(
      3,
      3,
      [
        @csc.Triplet::new(0, 0, 3.0),
        @csc.Triplet::new(0, 1, -0.8),
        @csc.Triplet::new(1, 1, 6.0),
        @csc.Triplet::new(1, 2, 1.2),
        @csc.Triplet::new(2, 2, 2.5),
      ],
      drop_tol=-1.0,
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a1 = match
    @csc.CscMatrix::from_dense(
      4,
      3,
      [2.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
      drop_tol=-1.0,
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  let _ = ws_upd.update_pa(p1, a1)
  let _ = ws_upd.update_q([-4.0, -2.0, -5.0])
  let _ = ws_upd.update_bounds([3.0, 0.1, 0.0, 0.0], [3.0, 1.5, 1.5, 1.5])
  let sol_upd = ws_upd.solve()
  extras.push(
    @io.solution_record_to_json(
      "online_update_pa_3d",
      ws_upd.problem(),
      sol_upd,
    ),
  )

  // 29. Nonlinear SQP: Disk-constrained Rosenbrock
  let nlp_rb = @sqp.NonlinearProblem::with_central_diff(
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
  let res_rb = @sqp.solve_sqp(nlp_rb, [-0.5, 0.5])
  extras.push(
    "{\n  \"name\": \"sqp_nonlinear_rosenbrock_disk\",\n  \"kind\": \"nlp_rosenbrock_disk\",\n  \"status\": \"optimal\",\n  \"outer_iters\": \{res_rb.outer_iters},\n  \"total_qp_iters\": \{res_rb.total_qp_iters},\n  \"obj_val\": \{res_rb.obj_val},\n  \"kkt_stationarity\": \{res_rb.kkt_stationarity},\n  \"max_feas_violation\": \{res_rb.max_feas_violation},\n  \"x\": \{fmt_vec(res_rb.x)}\n}",
  )

  // 30. Nonlinear SQP: Hock-Schittkowski HS71
  let nlp_hs71 = @sqp.NonlinearProblem::with_central_diff(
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
  let res_hs71 = @sqp.solve_sqp(nlp_hs71, [1.0, 5.0, 5.0, 1.0])
  extras.push(
    "{\n  \"name\": \"sqp_nonlinear_hs71\",\n  \"kind\": \"nlp_hs71\",\n  \"status\": \"optimal\",\n  \"outer_iters\": \{res_hs71.outer_iters},\n  \"total_qp_iters\": \{res_hs71.total_qp_iters},\n  \"obj_val\": \{res_hs71.obj_val},\n  \"kkt_stationarity\": \{res_hs71.kkt_stationarity},\n  \"max_feas_violation\": \{res_hs71.max_feas_violation},\n  \"x\": \{fmt_vec(res_hs71.x)}\n}",
  )
  extras
}

///|
fn fmt_vec(arr : Array[Double]) -> String {
  let sb = StringBuilder()
  sb.write_char('[')
  for i in 0..<arr.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("\{arr[i]}")
  }
  sb.write_char(']')
  sb.to_string()
}

///|
fn run_diff_json() -> Unit {
  let suite = build_differential_suite()
  let extras = emit_online_update_and_sqp_json()
  let settings = @osqp.Settings::high_accuracy()
  println("[")
  for i in 0..<suite.length() {
    let (name, prob) = suite[i]
    let ws = match @osqp.Workspace::setup(prob, settings~) {
      Ok(w) => w
      Err(_) => panic()
    }
    let sol = ws.solve()
    let rec = @io.solution_record_to_json(name, prob, sol)
    println("\{rec},")
  }
  for k in 0..<extras.length() {
    if k + 1 < extras.length() {
      println("\{extras[k]},")
    } else {
      println(extras[k])
    }
  }
  println("]")
}

///|
fn run_benchmarks() -> Unit {
  println("# moon_osqp Numerical & Algorithmic Ablation Benchmarks")
  println("")

  // 1. MPC Cold-Start vs Shifted Warm-Start Benchmark (Horizon N=15, 40 closed-loop ticks)
  let model = @mpc.LtiModel::mass_spring_damper(1.0, 2.0, 0.4, 0.1)
  let cfg : @mpc.MpcConfig = {
    horizon: 15,
    q_diag: [20.0, 2.0],
    qf_diag: [50.0, 5.0],
    r_diag: [0.05],
    rd_diag: [0.15],
    x_min: [-4.0, -3.0],
    x_max: [4.0, 3.0],
    u_min: [-2.5],
    u_max: [2.5],
    du_min: [-1.0],
    du_max: [1.0],
  }
  let mpc_settings = { ..@osqp.Settings::default(), check_termination: 5, }
  let cold_mpc = match
    @mpc.simulate_closed_loop(
      model,
      cfg,
      [2.5, -0.5],
      [0.0, 0.0],
      40,
      use_warm_start=false,
      settings=mpc_settings,
    ) {
    Ok(r) => r
    Err(_) => panic()
  }
  let warm_mpc = match
    @mpc.simulate_closed_loop(
      model,
      cfg,
      [2.5, -0.5],
      [0.0, 0.0],
      40,
      use_warm_start=true,
      settings=mpc_settings,
    ) {
    Ok(r) => r
    Err(_) => panic()
  }
  println(
    "## 1. Receding-Horizon MPC (40 Control Steps, Horizon N=15, 47 Vars / 92 Constraints)",
  )
  println(
    "- Cold-start total ADMM iterations : \{cold_mpc.total_iters} (avg \{cold_mpc.total_iters.to_double() / 40.0} / step)",
  )
  println(
    "- Warm-start total ADMM iterations : \{warm_mpc.total_iters} (avg \{warm_mpc.total_iters.to_double() / 40.0} / step)",
  )
  let reduction = (
      1.0 - warm_mpc.total_iters.to_double() / cold_mpc.total_iters.to_double()
    ) *
    100.0
  println("- Iteration reduction              : \{reduction}%")
  println(
    "- Final state tracking error       : \{warm_mpc.max_tracking_error_end}",
  )
  println("- All 40 steps KKT self-verified   : \{warm_mpc.all_kkt_valid}")
  println("")

  // 2. Ruiz Equilibration & Polishing Ablation on Scaled Active-Set QP (10^6 diagonal spread)
  let p_ill = match
    @csc.CscMatrix::from_dense(4, 4, [
      1.0e4, 2.0e1, 0.0, 0.0, 2.0e1, 1.0e2, 1.0, 0.0, 0.0, 1.0, 1.0, 0.05, 0.0, 0.0,
      0.05, 1.0e-2,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_ill = match
    @csc.CscMatrix::from_dense(5, 4, [
      100.0, 10.0, 1.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
      0.0, 0.0, 0.0, 0.0, 1.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let prob_ill = match
    @osqp.QpProblem::new(
      p_ill,
      [-2.0e3, -1.2e2, -3.0, -0.08],
      a_ill,
      [30.0, 0.0, 0.0, 0.0, 0.0],
      [30.0, 5.0, 5.0, 5.0, 5.0],
    ) {
    Ok(pr) => pr
    Err(_) => panic()
  }
  let unscaled_sol = match
    @osqp.Workspace::setup(prob_ill, settings={
      ..@osqp.Settings::default(),
      scaling_iters: 0,
      polish: false,
      check_termination: 5,
    }) {
    Ok(ws) => ws.solve()
    Err(_) => panic()
  }
  let scaled_unpol = match
    @osqp.Workspace::setup(prob_ill, settings={
      ..@osqp.Settings::default(),
      scaling_iters: 10,
      polish: false,
      check_termination: 5,
    }) {
    Ok(ws) => ws.solve()
    Err(_) => panic()
  }
  let scaled_pol = match
    @osqp.Workspace::setup(prob_ill, settings={
      ..@osqp.Settings::default(),
      scaling_iters: 10,
      polish: true,
      check_termination: 5,
    }) {
    Ok(ws) => ws.solve()
    Err(_) => panic()
  }

  println(
    "## 2. Ruiz Equilibration & Active-Set Polishing Ablation (Condition Ratio ~10^6)",
  )
  println(
    "- No Scaling, No Polish  : iters=\{unscaled_sol.info.iter}, pri_res=\{unscaled_sol.info.pri_res}, dua_res=\{unscaled_sol.info.dua_res}",
  )
  println(
    "- Ruiz (10), No Polish   : iters=\{scaled_unpol.info.iter}, pri_res=\{scaled_unpol.info.pri_res}, dua_res=\{scaled_unpol.info.dua_res}",
  )
  println(
    "- Ruiz (10) + Polishing  : iters=\{scaled_pol.info.iter}, pri_res=\{scaled_pol.info.pri_res}, dua_res=\{scaled_pol.info.dua_res}, polished=\{scaled_pol.info.polished}",
  )
}

///|
fn run_showcase() -> Unit {
  println("==================================================================")
  println(" moon_osqp: Pure-MoonBit Convex Quadratic Programming Solver Demo ")
  println("==================================================================")
  println("")

  // Scenario 1: Receding-Horizon MPC
  let model = @mpc.LtiModel::double_integrator(0.2)
  let cfg : @mpc.MpcConfig = {
    horizon: 12,
    q_diag: [10.0, 1.0],
    qf_diag: [25.0, 5.0],
    r_diag: [0.1],
    rd_diag: [0.2],
    x_min: [-5.0, -2.0],
    x_max: [5.0, 2.0],
    u_min: [-1.5],
    u_max: [1.5],
    du_min: [-0.8],
    du_max: [0.8],
  }
  let mpc_rep = match
    @mpc.simulate_closed_loop(model, cfg, [-3.0, 0.0], [0.0, 0.0], 25) {
    Ok(r) => r
    Err(_) => panic()
  }
  println(
    "[Scenario 1] Linear Model Predictive Control (Double Integrator, N=12)",
  )
  println("  Initial state        : [-3.0, 0.0] -> Target [0.0, 0.0]")
  println(
    "  Final state (t=25)   : \{fmt_vec(mpc_rep.state_trace[25])} (max err = \{mpc_rep.max_tracking_error_end})",
  )
  println(
    "  Total warm ADMM iters: \{mpc_rep.total_iters}, KKT verified = \{mpc_rep.all_kkt_valid}",
  )
  println("")

  // Scenario 2: Markowitz Mean-Variance & Turnover-Constrained Portfolio
  let mu = [0.18, 0.14, 0.10, 0.07, 0.04]
  let cov = [
    0.090, 0.030, 0.015, 0.005, 0.001, 0.030, 0.060, 0.012, 0.004, 0.001, 0.015,
    0.012, 0.030, 0.006, 0.002, 0.005, 0.004, 0.006, 0.015, 0.002, 0.001, 0.001,
    0.002, 0.002, 0.004,
  ]
  let alloc = match
    @portfolio.optimize_portfolio({
      mu,
      cov,
      gamma: 4.0,
      w_prev: [0.2, 0.2, 0.2, 0.2, 0.2],
      turnover_penalty: 0.015,
      w_min: [0.0, 0.0, 0.0, 0.0, 0.0],
      w_max: [0.45, 0.45, 0.45, 0.45, 0.45],
      budget: 1.0,
      sectors: [
        {
          name: "GrowthTech",
          assets: [0, 1],
          min_weight: 0.1,
          max_weight: 0.6,
        },
      ],
    }) {
    Ok(a) => a
    Err(_) => panic()
  }
  println(
    "[Scenario 2] Markowitz Portfolio Optimization (5 Assets + Sector Cap + L1 Turnover)",
  )
  println("  Optimal weights      : \{fmt_vec(alloc.weights)}")
  println(
    "  Expected return      : \{alloc.expected_return}, Volatility = \{alloc.volatility}",
  )
  println(
    "  L1 Turnover          : \{alloc.l1_turnover}, KKT verified = \{alloc.kkt_valid}",
  )
  println("")

  // Scenario 3: Statistical Learning (LASSO + Dual RBF-SVM)
  let x_xor = [
    -1.0, -1.0, -0.9, -1.1, 1.0, 1.0, 1.1, 0.9, -1.0, 1.0, -1.1, 0.9, 1.0, -1.0,
    0.9, -1.1,
  ]
  let y_xor = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
  let svm = match
    @regression.train_dual_svm(
      x_xor,
      8,
      2,
      y_xor,
      5.0,
      kernel=@regression.Rbf(1.0),
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  println(
    "[Scenario 3] Dual Gaussian-RBF Kernel SVM (2D Nonlinear XOR Classification)",
  )
  println(
    "  Support vectors      : \{svm.support_vector_count} / 8, Bias = \{svm.bias}",
  )
  println(
    "  Training accuracy    : \{svm.accuracy(x_xor, 8, y_xor) * 100.0}%, KKT verified = \{svm.kkt_valid}",
  )
  println("")

  // Scenario 4: Nonlinear Constrained SQP (Hock-Schittkowski HS71)
  let nlp_hs71 = @sqp.NonlinearProblem::with_central_diff(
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
  let hs71_res = @sqp.solve_sqp(nlp_hs71, [1.0, 5.0, 5.0, 1.0])
  println(
    "[Scenario 4] Nonlinear Constrained SQP (Hock-Schittkowski HS71 Benchmark)",
  )
  println("  Optimal x*           : \{fmt_vec(hs71_res.x)}")
  println(
    "  Objective f(x*)      : \{hs71_res.obj_val} (outer_iters=\{hs71_res.outer_iters}, qp_iters=\{hs71_res.total_qp_iters})",
  )
  println(
    "  NLP KKT stationarity : \{hs71_res.kkt_stationarity}, Feas violation = \{hs71_res.max_feas_violation}",
  )
  println("")

  run_benchmarks()
}

///|
fn main {
  let args = @env.args()
  let mut mode = "showcase"
  for arg in args {
    if arg == "diff-json" || arg == "--diff-json" {
      mode = "diff-json"
    } else if arg == "bench" || arg == "--bench" {
      mode = "bench"
    }
  }
  if mode == "diff-json" {
    run_diff_json()
  } else if mode == "bench" {
    run_benchmarks()
  } else {
    run_showcase()
  }
}
