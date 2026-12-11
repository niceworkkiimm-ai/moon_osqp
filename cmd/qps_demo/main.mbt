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
/// Minimal standalone example demonstrating Maros-Meszaros `.qps` parsing,
/// active-set solution polishing, and independent KKT optimality verification.
/// Run with: `moon run cmd/qps_demo`
fn main {
  let qps =
    #|NAME          HS35_BENCHMARK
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
    #|    X3  X3  2.0
    #|ENDATA
    #|
  let doc = match @io.parse_qps(qps) {
    Ok(d) => d
    Err(_) => {
      println("QPS parse failed")
      return
    }
  }
  let ws = match
    @osqp.Workspace::setup(
      doc.problem,
      settings=@osqp.Settings::high_accuracy(),
    ) {
    Ok(w) => w
    Err(_) => {
      println("Setup failed")
      return
    }
  }
  let sol = ws.solve()
  let audit = @osqp.verify_kkt(doc.problem, sol.x, sol.y, tol=1.0e-6)
  println("Problem      : \{doc.name} (vars=\{doc.var_names.length()})")
  println(
    "Status       : \{@io.status_to_string(sol.info.status)} (polished=\{sol.info.polished}, iter=\{sol.info.iter})",
  )
  // Analytical optimum of HS35 (offset +9): x* = [4/3, 7/9, 4/9], QP obj = -80/9 = -8.8888888889
  println("Optimal x*   : \{fmt_vec(sol.x)}")
  println(
    "QP Objective : \{sol.info.obj_val} (with +9 constant = \{sol.info.obj_val + 9.0})",
  )
  println(
    "KKT Verified : \{audit.valid} (stationarity=\{audit.stationarity_residual}, gap=\{audit.duality_gap})",
  )
}
