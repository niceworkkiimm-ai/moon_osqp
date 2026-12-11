///|
test "CSC matrix structural validators, combinators, norms, and permutations" {
  // Validate errors on bad inputs
  assert_true(
    @csc.CscMatrix::validate(-1, 2, [0, 0, 0], [], [])
    is Err(@csc.InvalidDimensions(-1, 2)),
  )
  assert_true(
    @csc.CscMatrix::validate(2, 2, [0, 0], [], [])
    is Err(@csc.InvalidColPtrLength(2, 3)),
  )
  assert_true(
    @csc.CscMatrix::validate(2, 3, [0, 2, 1, 2], [0, 1], [1.0, 2.0])
    is Err(@csc.NonMonotonicColPtr(1, 2, 1)),
  )
  assert_true(
    @csc.CscMatrix::validate(2, 2, [0, 2, 2], [1, 0], [1.0, 2.0])
    is Err(@csc.UnsortedOrDuplicateRow(0, 1, 0)),
  )

  let d = @csc.CscMatrix::diagonal([3.0, -4.0])
  assert_true((d.inf_norm() - 4.0).abs() < 1.0e-12)
  assert_true((d.frobenius_norm() - 5.0).abs() < 1.0e-12)

  let y = [1.0, 2.0]
  d.matvec_add(2.0, [1.0, -1.0], 0.5, y)
  // y = 2 * [3, 4] + 0.5 * [1, 2] = [6.5, 9.0]
  assert_true((y[0] - 6.5).abs() < 1.0e-12)
  assert_true((y[1] - 9.0).abs() < 1.0e-12)

  d.tmatvec_add(1.0, [2.0, 1.0], 1.0, y)
  assert_true((y[0] - 12.5).abs() < 1.0e-12)
  assert_true((y[1] - 5.0).abs() < 1.0e-12)

  // vstack, hstack, block_diag
  let id2 = @csc.CscMatrix::identity(2)
  let vs = match @csc.CscMatrix::vstack(d, id2) {
    Ok(m) => m
    Err(_) => panic()
  }
  assert_eq(vs.nrows, 4)
  assert_eq(vs.ncols, 2)

  let hs = match @csc.CscMatrix::hstack(d, id2) {
    Ok(m) => m
    Err(_) => panic()
  }
  assert_eq(hs.nrows, 2)
  assert_eq(hs.ncols, 4)

  let bd = @csc.CscMatrix::block_diag([d, id2])
  assert_eq(bd.nrows, 4)
  assert_eq(bd.ncols, 4)
  assert_eq(bd.get(0, 0), 3.0)
  assert_eq(bd.get(3, 3), 1.0)

  // Non-symmetric full matrix detection (lower entry -1.0 != upper entry 3.0)
  let asym = match @csc.CscMatrix::from_dense(2, 2, [1.0, 3.0, -1.0, 2.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  assert_true(asym.to_upper_triangular() is Err(@csc.NotSymmetric(_, _, _, _)))

  // Permutation roundtrip
  let p_opt = @csc.Permutation::from_array([2, 0, 1])
  let perm = match p_opt {
    Some(p) => p
    None => panic()
  }
  let orig = [10.0, 20.0, 30.0]
  let pv = perm.permute_vec(orig)
  let back = perm.unpermute_vec(pv)
  assert_eq(back, orig)
  assert_true(@csc.Permutation::from_array([0, 0, 1]) is None)
}
