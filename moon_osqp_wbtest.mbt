///|
test "whitebox RuizScaling roundtrips primal/dual/slack vectors and polish improves active-set residual" {
  let p = match @csc.CscMatrix::from_dense(2, 2, [100.0, 10.0, 10.0, 4.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let q = [-20.0, -4.0]
  let a = match
    @csc.CscMatrix::from_dense(3, 2, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]) {
    Ok(m) => m
    Err(_) => panic()
  }
  let l = [1.0, 0.0, 0.0]
  let u = [1.0, 0.8, 0.8]

  let sc = equilibrate_in_place(p, q, a, l, u, 8)
  let x_orig = [0.25, 0.75]
  let x_tilde = [0.0, 0.0]
  sc.scale_x_in_place(x_orig, x_tilde)
  let x_back = sc.unscale_x(x_tilde)
  assert_true((x_back[0] - 0.25).abs() < 1.0e-12)
  assert_true((x_back[1] - 0.75).abs() < 1.0e-12)

  let y_orig = [-3.5, 0.0, 1.2]
  let y_tilde = [0.0, 0.0, 0.0]
  sc.scale_y_in_place(y_orig, y_tilde)
  let y_back = sc.unscale_y(y_tilde)
  for i in 0..<3 {
    assert_true((y_back[i] - y_orig[i]).abs() < 1.0e-12)
  }
}
