///|
test "qdldl solves symmetric positive definite and quasi-definite systems accurately" {
  // Quasi-definite 4x4 system: top-left 2x2 SPD, bottom-right 2x2 negative definite
  // [ 4.0  1.0  1.0  0.0 ]
  // [ 1.0  3.0  2.0 -1.0 ]
  // [ 1.0  2.0 -0.5  0.0 ]
  // [ 0.0 -1.0  0.0 -2.0 ]
  let triplets = [
    @csc.Triplet::new(0, 0, 4.0),
    @csc.Triplet::new(0, 1, 1.0),
    @csc.Triplet::new(1, 1, 3.0),
    @csc.Triplet::new(0, 2, 1.0),
    @csc.Triplet::new(1, 2, 2.0),
    @csc.Triplet::new(2, 2, -0.5),
    @csc.Triplet::new(1, 3, -1.0),
    @csc.Triplet::new(3, 3, -2.0),
  ]
  let k = match @csc.CscMatrix::from_triplets(4, 4, triplets) {
    Ok(m) => m
    Err(_) => panic()
  }
  let sym = match @qdldl.compute_symbolic(k) {
    Ok(s) => s
    Err(_) => panic()
  }
  let ws = @qdldl.QdldlWorkspace::new(sym)
  match ws.factor(k) {
    Ok(_) => ()
    Err(_) => panic()
  }
  assert_eq(ws.positive_inertia(), 2)

  let b = [5.0, -2.0, 3.5, 1.25]
  let x = ws.solve(b)
  let kx = k.sym_upper_matvec_alloc(x)
  for i in 0..<4 {
    assert_true((kx[i] - b[i]).abs() < 1.0e-12)
  }
}

///|
test "kkt_system handles rank-deficient P, fast rho updates, and iterative refinement" {
  // P = [1, 1; 1, 1] (rank-1 PSD!), sigma = 1e-6
  let p_upper = match
    @csc.CscMatrix::from_triplets(2, 2, [
      @csc.Triplet::new(0, 0, 1.0),
      @csc.Triplet::new(0, 1, 1.0),
      @csc.Triplet::new(1, 1, 1.0),
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let a_mat = match @csc.CscMatrix::from_dense(2, 2, [1.0, 0.0, 1.0, 2.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let rho_inv = [10.0, 0.001]
  let kkt = match @qdldl.KktSystem::build(p_upper, a_mat, 1.0e-6, rho_inv) {
    Ok(sys) => sys
    Err(_) => panic()
  }

  let rhs = [1.0, -3.0, 0.5, 2.0]
  let sol = Array::make(4, 0.0)
  kkt.solve_refined_in_place(rhs, sol, 2)
  let check = kkt.kkt_mat.sym_upper_matvec_alloc(sol)
  for i in 0..<4 {
    assert_true((check[i] - rhs[i]).abs() < 1.0e-11)
  }

  // Update rho_inv without rebuilding symbolic structure
  let rho_inv_new = [0.25, 0.01]
  match kkt.update_rho_inv(rho_inv_new) {
    Ok(_) => ()
    Err(_) => panic()
  }
  kkt.solve_refined_in_place(rhs, sol, 2)
  let check2 = kkt.kkt_mat.sym_upper_matvec_alloc(sol)
  for i in 0..<4 {
    assert_true((check2[i] - rhs[i]).abs() < 1.0e-11)
  }
}

///|
test "qdldl rejects missing diagonal entry" {
  let bad = match
    @csc.CscMatrix::from_triplets(2, 2, [@csc.Triplet::new(0, 0, 1.0)]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let res = @qdldl.compute_symbolic(bad)
  assert_true(res is Err(@qdldl.MissingDiagonal(1)))
}
