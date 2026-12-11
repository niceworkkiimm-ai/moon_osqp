///|
/// Convenience one-shot convex QP solver from sparse `(P, q, A, l, u)`.
pub fn solve_qp(
  p : @csc.CscMatrix,
  q : Array[Double],
  a : @csc.CscMatrix,
  l : Array[Double],
  u : Array[Double],
  settings~ : Settings = Settings::default(),
) -> Result[Solution, OsqpError] {
  let prob = match QpProblem::new(p, q, a, l, u) {
    Ok(pr) => pr
    Err(e) => return Err(e)
  }
  let ws = match Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  Ok(ws.solve())
}

///|
/// Convenience one-shot convex QP solver from row-major dense `p_dense` (`n x n`)
/// and `a_dense` (`m x n`).
pub fn solve_dense_qp(
  n : Int32,
  m : Int32,
  p_dense : Array[Double],
  q : Array[Double],
  a_dense : Array[Double],
  l : Array[Double],
  u : Array[Double],
  settings~ : Settings = Settings::default(),
) -> Result[Solution, OsqpError] {
  let p = match @csc.CscMatrix::from_dense(n, n, p_dense) {
    Ok(mat) => mat
    Err(_) =>
      return Err(InvalidProblemDimension("p_dense length must equal n * n"))
  }
  let a = match @csc.CscMatrix::from_dense(m, n, a_dense) {
    Ok(mat) => mat
    Err(_) =>
      return Err(InvalidProblemDimension("a_dense length must equal m * n"))
  }
  solve_qp(p, q, a, l, u, settings~)
}
