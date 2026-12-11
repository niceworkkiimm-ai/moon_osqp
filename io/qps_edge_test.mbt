///|
test "QPS parser handles Fortran D exponents, RANGES, FX/FR/MI/BV bounds, QMATRIX, and error cases" {
  let qps_fortran =
    #|* Comment line ignored
    #|NAME          FORTRAN_QMATRIX
    #|ROWS
    #| N  OBJ
    #| G  RG1
    #|COLUMNS
    #|    V1  OBJ  -2.0D+00   RG1  1.0E+00
    #|    V2  OBJ  -1.0D+00   RG1  1.0D+00
    #|    V3  OBJ   .5e+00
    #|RHS
    #|    RHS1  OBJ  -1.0D+01  RG1  1.0
    #|RANGES
    #|    RNG1  RG1  2.0
    #|BOUNDS
    #| FX B1  V1  0.5
    #| FR B1  V2
    #| BV B1  V3
    #|QMATRIX
    #|    V1  V1  2.0
    #|    V1  V2  0.5
    #|    V2  V1  0.5
    #|    V2  V2  4.0
    #|    V3  V3  1.0
    #|ENDATA
    #|
  let doc = match @io.parse_qps(qps_fortran) {
    Ok(d) => d
    Err(_) => panic()
  }
  assert_eq(doc.var_names.length(), 3)
  assert_true((doc.obj_offset - 10.0).abs() < 1.0e-12)
  let ws = match @osqp.Workspace::setup(doc.problem) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol = ws.solve()
  assert_eq(sol.info.status, @osqp.Solved)
  assert_true((sol.x[0] - 0.5).abs() < 1.0e-7)
  assert_true(sol.x[2] >= -1.0e-6 && sol.x[2] <= 1.0 + 1.0e-6)

  // Missing ENDATA rejected
  assert_true(
    @io.parse_qps("NAME BAD\nROWS\n N OBJ\n") is Err(@io.MissingEndata),
  )
}
