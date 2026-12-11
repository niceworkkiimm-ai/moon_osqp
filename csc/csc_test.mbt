///|
test "from_triplets merges duplicates and sorts rows" {
  let triplets = [
    @csc.Triplet::new(2, 1, 3.0),
    @csc.Triplet::new(0, 0, 1.5),
    @csc.Triplet::new(2, 1, 1.25),
    @csc.Triplet::new(1, 0, -2.0),
    @csc.Triplet::new(0, 1, 0.0),
  ]
  let m = match @csc.CscMatrix::from_triplets(3, 2, triplets) {
    Ok(mat) => mat
    Err(_) => panic()
  }
  assert_eq(m.nnz(), 3)
  assert_eq(m.get(0, 0), 1.5)
  assert_eq(m.get(1, 0), -2.0)
  assert_eq(m.get(2, 1), 4.25)
  assert_eq(m.get(0, 1), 0.0)
}

///|
test "matvec, tmatvec, transpose and matmul consistency" {
  let a = match
    @csc.CscMatrix::from_dense(2, 3, [1.0, 0.0, -2.0, 3.0, 4.0, 0.5]) {
    Ok(mat) => mat
    Err(_) => panic()
  }
  let x = [2.0, -1.0, 3.0]
  let ax = a.matvec_alloc(x)
  assert_true((ax[0] - -4.0).abs() < 1.0e-12)
  assert_true((ax[1] - 3.5).abs() < 1.0e-12)

  let at = a.transpose()
  let y = [1.5, -2.0]
  let aty1 = a.tmatvec_alloc(y)
  let aty2 = at.matvec_alloc(y)
  for j in 0..<3 {
    assert_true((aty1[j] - aty2[j]).abs() < 1.0e-12)
  }

  let ata = match @csc.CscMatrix::matmul(at, a) {
    Ok(mat) => mat
    Err(_) => panic()
  }
  assert_eq(ata.nrows, 3)
  assert_eq(ata.ncols, 3)
  // (A^T A)_{0,0} = 1^2 + 3^2 = 10
  assert_true((ata.get(0, 0) - 10.0).abs() < 1.0e-12)
  // (A^T A)_{1,0} = 0*1 + 4*3 = 12
  assert_true((ata.get(1, 0) - 12.0).abs() < 1.0e-12)
}

///|
test "symmetric upper triangular matvec and quadratic form" {
  let full = match
    @csc.CscMatrix::from_dense(3, 3, [
      4.0, 1.0, -0.5, 1.0, 3.0, 2.0, -0.5, 2.0, 5.0,
    ]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let upper = match full.to_upper_triangular() {
    Ok(u) => u
    Err(_) => panic()
  }
  let x = [1.2, -0.7, 2.5]
  let y_full = full.matvec_alloc(x)
  let y_sym = upper.sym_upper_matvec_alloc(x)
  let mut dot = 0.0
  for i in 0..<3 {
    assert_true((y_full[i] - y_sym[i]).abs() < 1.0e-12)
    dot = dot + x[i] * y_full[i]
  }
  let qf = upper.quad_form_sym_upper(x)
  assert_true((qf - dot).abs() < 1.0e-12)
}

///|
test "rcm_ordering reduces bandwidth and preserves quadratic form" {
  // Star/path hybrid with deliberately poor initial vertex numbering:
  // Path 0 - 5 - 1 - 4 - 2 - 3
  let edges = [(0, 5), (5, 1), (1, 4), (4, 2), (2, 3)]
  let triplets : Array[@csc.Triplet] = []
  for i in 0..<6 {
    triplets.push(@csc.Triplet::new(i, i, 4.0))
  }
  for e in edges {
    let (u, v) = e
    let (r, c) = if u < v { (u, v) } else { (v, u) }
    triplets.push(@csc.Triplet::new(r, c, -1.0))
  }
  let k = match @csc.CscMatrix::from_triplets(6, 6, triplets) {
    Ok(m) => m
    Err(_) => panic()
  }
  let bw_before = @csc.symmetric_bandwidth(k)
  let perm = @csc.rcm_ordering(k)
  let k_perm = @csc.permute_sym_upper(k, perm)
  let bw_after = @csc.symmetric_bandwidth(k_perm)
  assert_eq(bw_before, 5)
  assert_eq(bw_after, 1)

  let x = [0.5, -1.2, 2.0, 0.3, -0.8, 1.7]
  let xp = perm.permute_vec(x)
  let q1 = k.quad_form_sym_upper(x)
  let q2 = k_perm.quad_form_sym_upper(xp)
  assert_true((q1 - q2).abs() < 1.0e-12)
}
