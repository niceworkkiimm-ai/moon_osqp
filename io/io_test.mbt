///|
test "QPS parser solves Maros-Meszaros HS21 / OSQP demo QPS and roundtrips export_qps" {
  let qps_text =
    #|NAME          OSQP_DEMO
    #|ROWS
    #| N  COST
    #| E  SUM1
    #|COLUMNS
    #|    X1        COST      1.0            SUM1      1.0
    #|    X2        COST      1.0            SUM1      1.0
    #|RHS
    #|    RHS1      SUM1      1.0
    #|BOUNDS
    #| LO BND1      X1        0.0
    #| UP BND1      X1        0.7
    #| LO BND1      X2        0.0
    #| UP BND1      X2        0.7
    #|QUADOBJ
    #|    X1        X1        4.0
    #|    X1        X2        1.0
    #|    X2        X2        2.0
    #|ENDATA
    #|
  let doc = match @io.parse_qps(qps_text) {
    Ok(d) => d
    Err(_) => panic()
  }
  assert_eq(doc.name, "OSQP_DEMO")
  let ws = match @osqp.Workspace::setup(doc.problem) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol = ws.solve()
  assert_eq(sol.info.status, @osqp.Solved)
  assert_true((sol.x[0] - 0.3).abs() < 1.0e-7)
  assert_true((sol.x[1] - 0.7).abs() < 1.0e-7)
  assert_true((sol.info.obj_val - 1.88).abs() < 1.0e-7)

  // Round-trip through export_qps -> parse_qps -> solve
  let exported = @io.export_qps("ROUNDTRIP", doc.problem)
  let doc2 = match @io.parse_qps(exported) {
    Ok(d) => d
    Err(_) => panic()
  }
  let ws2 = match @osqp.Workspace::setup(doc2.problem) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol2 = ws2.solve()
  assert_eq(sol2.info.status, @osqp.Solved)
  assert_true((sol2.info.obj_val - 1.88).abs() < 1.0e-7)

  let js = @io.solution_record_to_json("OSQP_DEMO", doc.problem, sol)
  assert_true(js.contains("\"status\": \"solved\""))
  assert_true(js.contains("\"kkt_valid\": true"))
}
