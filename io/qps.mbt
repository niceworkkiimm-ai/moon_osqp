///|
/// Errors encountered while parsing a Maros-Meszaros `.qps` / `.mps` document.
#derive(Eq, Debug)
pub(all) enum QpsError {
  InvalidSectionLine(Int32, String)
  UnknownRow(Int32, String)
  UnknownVariable(Int32, String)
  InvalidNumber(Int32, String)
  MissingEndata
  ProblemInvalid(@osqp.OsqpError)
}

///|
/// Parsed Maros-Meszaros QPS problem with variable/row symbol tables and constant offset.
#derive(Eq, Debug)
pub(all) struct QpsDocument {
  name : String
  var_names : Array[String]
  row_names : Array[String]
  obj_offset : Double
  problem : @osqp.QpProblem
}

///|
fn split_ws(line : String) -> Array[String] {
  let tokens : Array[String] = []
  let buf = StringBuilder()
  let mut in_tok = false
  for ch in line {
    if ch == ' ' || ch == '\t' || ch == '\r' {
      if in_tok {
        tokens.push(buf.to_string())
        buf.reset()
        in_tok = false
      }
    } else {
      buf.write_char(ch)
      in_tok = true
    }
  }
  if in_tok {
    tokens.push(buf.to_string())
  }
  tokens
}

///|

///|
/// Parse standard & Fortran-MPS floating-point numbers (`-1.25`, `.5`, `1.0e-4`, `2.5D+03`).
fn parse_f64(line_no : Int32, tok : String) -> Result[Double, QpsError] {
  let chars : Array[Char] = []
  for c in tok {
    chars.push(c)
  }
  let len = chars.length()
  if len == 0 {
    return Err(InvalidNumber(line_no, tok))
  }
  let mut pos = 0
  let mut neg = false
  if chars[pos] == '-' {
    neg = true
    pos = pos + 1
  } else if chars[pos] == '+' {
    pos = pos + 1
  }
  let mut mantissa = 0.0
  let mut saw_digit = false
  while pos < len && chars[pos] >= '0' && chars[pos] <= '9' {
    mantissa = mantissa * 10.0 +
      (chars[pos].to_int() - '0'.to_int()).to_double()
    saw_digit = true
    pos = pos + 1
  }
  let mut frac_scale = 0.1
  if pos < len && chars[pos] == '.' {
    pos = pos + 1
    while pos < len && chars[pos] >= '0' && chars[pos] <= '9' {
      mantissa = mantissa +
        (chars[pos].to_int() - '0'.to_int()).to_double() * frac_scale
      frac_scale = frac_scale * 0.1
      saw_digit = true
      pos = pos + 1
    }
  }
  if !saw_digit {
    return Err(InvalidNumber(line_no, tok))
  }
  let mut exp_val = 0
  let mut exp_neg = false
  if pos < len &&
    (
      chars[pos] == 'e' ||
      chars[pos] == 'E' ||
      chars[pos] == 'd' ||
      chars[pos] == 'D'
    ) {
    pos = pos + 1
    if pos < len && chars[pos] == '-' {
      exp_neg = true
      pos = pos + 1
    } else if pos < len && chars[pos] == '+' {
      pos = pos + 1
    }
    let mut saw_exp_digit = false
    while pos < len && chars[pos] >= '0' && chars[pos] <= '9' {
      exp_val = exp_val * 10 + (chars[pos].to_int() - '0'.to_int())
      saw_exp_digit = true
      pos = pos + 1
    }
    if !saw_exp_digit {
      return Err(InvalidNumber(line_no, tok))
    }
  }
  if pos != len {
    return Err(InvalidNumber(line_no, tok))
  }
  let mut val = mantissa
  if exp_val > 0 {
    let mut pow10 = 1.0
    let mut base = 10.0
    let mut e = exp_val
    while e > 0 {
      if (e & 1) == 1 {
        pow10 = pow10 * base
      }
      base = base * base
      e = e / 2
    }
    if exp_neg {
      val = val / pow10
    } else {
      val = val * pow10
    }
  }
  Ok(if neg { -val } else { val })
}

///|
fn find_or_insert(names : Array[String], key : String) -> Int32 {
  for i in 0..<names.length() {
    if names[i] == key {
      return i
    }
  }
  let idx = names.length()
  names.push(key)
  idx
}

///|
fn lookup_name(names : Array[String], key : String) -> Int32 {
  for i in 0..<names.length() {
    if names[i] == key {
      return i
    }
  }
  -1
}

///|
/// Parse a free-format Maros-Meszaros `.qps` / `.mps` string into a `QpsDocument`.
///
/// Supported sections: `NAME`, `ROWS` (`N`, `E`, `L`, `G`), `COLUMNS`, `RHS`,
/// `RANGES`, `BOUNDS` (`LO`, `UP`, `FX`, `FR`, `MI`, `PL`, `BV`), `QUADOBJ`, `ENDATA`.
/// Note: following standard QPS convention, `QUADOBJ` specifies symmetric matrix `P`
/// entries in `0.5 * x^T P x` (lower- or upper-triangular off-diagonal `(i, j, v)` sets `P_{ij} = P_{ji} = v`).
pub fn parse_qps(input : String) -> Result[QpsDocument, QpsError] {
  let mut name = "UNNAMED"
  let mut section = ""
  let mut saw_endata = false

  let row_names : Array[String] = []
  let row_types : Array[String] = []
  let mut obj_row_name = ""

  let var_names : Array[String] = []
  // Temporary COO storage over constraint rows & objective
  let col_entries : Array[(Int32, String, Double)] = []
  let rhs_entries : Array[(String, Double)] = []
  let range_entries : Array[(String, Double)] = []
  let bound_entries : Array[(String, Int32, Double)] = []
  let quad_entries : Array[(Int32, Int32, Double)] = []

  let mut line_no = 0
  for raw_line in input.split("\n") {
    line_no = line_no + 1
    let line = raw_line.to_owned()
    if line.length() == 0 || line.has_prefix("*") {
      continue
    }
    let starts_at_col0 = !(line.has_prefix(" ") || line.has_prefix("\t"))
    let toks = split_ws(line)
    if toks.length() == 0 {
      continue
    }

    if starts_at_col0 {
      let head = toks[0]
      if head == "NAME" {
        if toks.length() >= 2 {
          name = toks[1]
        }
        section = "NAME"
        continue
      } else if head == "ROWS" ||
        head == "COLUMNS" ||
        head == "RHS" ||
        head == "RANGES" ||
        head == "BOUNDS" ||
        head == "QUADOBJ" ||
        head == "QMATRIX" {
        section = head
        continue
      } else if head == "ENDATA" {
        saw_endata = true
        break
      }
    }

    if section == "ROWS" {
      if toks.length() < 2 {
        return Err(InvalidSectionLine(line_no, line))
      }
      let rtype = toks[0]
      let rname = toks[1]
      if rtype == "N" {
        if obj_row_name == "" {
          obj_row_name = rname
        }
      } else if rtype == "E" || rtype == "L" || rtype == "G" {
        row_names.push(rname)
        row_types.push(rtype)
      } else {
        return Err(InvalidSectionLine(line_no, line))
      }
    } else if section == "COLUMNS" {
      if toks.length() < 3 || (toks.length() >= 2 && toks[1] == "'MARKER'") {
        continue
      }
      let v_idx = find_or_insert(var_names, toks[0])
      let v1 = match parse_f64(line_no, toks[2]) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      col_entries.push((v_idx, toks[1], v1))
      if toks.length() >= 5 {
        let v2 = match parse_f64(line_no, toks[4]) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        col_entries.push((v_idx, toks[3], v2))
      }
    } else if section == "RHS" {
      // Either `RHSNAME ROW1 VAL1 [ROW2 VAL2]` or `ROW1 VAL1`
      let start_idx = if toks.length() == 2 || toks.length() == 4 {
        0
      } else {
        1
      }
      let mut k = start_idx
      while k + 1 < toks.length() {
        let val = match parse_f64(line_no, toks[k + 1]) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        rhs_entries.push((toks[k], val))
        k = k + 2
      }
    } else if section == "RANGES" {
      let start_idx = if toks.length() == 2 || toks.length() == 4 {
        0
      } else {
        1
      }
      let mut k = start_idx
      while k + 1 < toks.length() {
        let val = match parse_f64(line_no, toks[k + 1]) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        range_entries.push((toks[k], val))
        k = k + 2
      }
    } else if section == "BOUNDS" {
      if toks.length() < 3 {
        return Err(InvalidSectionLine(line_no, line))
      }
      let btype = toks[0]
      // Handle optional bound-vector name: `LO BND1 X1 0.0` vs `LO X1 0.0`
      let (var_tok, val_tok_opt) = if btype == "FR" ||
        btype == "MI" ||
        btype == "PL" ||
        btype == "BV" {
        let vt = if toks.length() >= 3 { toks[2] } else { toks[1] }
        (vt, None)
      } else if toks.length() >= 4 {
        (toks[2], Some(toks[3]))
      } else {
        (toks[1], Some(toks[2]))
      }
      let v_idx = lookup_name(var_names, var_tok)
      if v_idx == -1 {
        return Err(UnknownVariable(line_no, var_tok))
      }
      let bval = match val_tok_opt {
        Some(vt) =>
          match parse_f64(line_no, vt) {
            Ok(v) => v
            Err(e) => return Err(e)
          }
        None => 0.0
      }
      bound_entries.push((btype, v_idx, bval))
    } else if section == "QUADOBJ" || section == "QMATRIX" {
      if toks.length() < 3 {
        return Err(InvalidSectionLine(line_no, line))
      }
      let i_idx = lookup_name(var_names, toks[0])
      let j_idx = lookup_name(var_names, toks[1])
      if i_idx == -1 {
        return Err(UnknownVariable(line_no, toks[0]))
      }
      if j_idx == -1 {
        return Err(UnknownVariable(line_no, toks[1]))
      }
      let val = match parse_f64(line_no, toks[2]) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      if section == "QMATRIX" && i_idx != j_idx {
        // QMATRIX lists both (i,j) and (j,i); keep upper triangle only
        if i_idx < j_idx {
          quad_entries.push((i_idx, j_idx, val))
        }
      } else {
        let (r, c) = if i_idx <= j_idx {
          (i_idx, j_idx)
        } else {
          (j_idx, i_idx)
        }
        quad_entries.push((r, c, val))
      }
    }
  }

  if !saw_endata {
    return Err(MissingEndata)
  }

  let n = var_names.length()
  let m_rows = row_names.length()
  let q = Array::make(n, 0.0)
  let a_trips : Array[@csc.Triplet] = []

  for entry in col_entries {
    let (v_idx, rname, val) = entry
    if rname == obj_row_name {
      q[v_idx] = q[v_idx] + val
    } else {
      let r_idx = lookup_name(row_names, rname)
      if r_idx != -1 {
        a_trips.push(@csc.Triplet::new(r_idx, v_idx, val))
      } else {
        // Ignore secondary N rows; reject unknown constraint rows
        return Err(UnknownRow(0, rname))
      }
    }
  }

  let rhs_vec = Array::make(m_rows, 0.0)
  let mut obj_offset = 0.0
  for entry in rhs_entries {
    let (rname, val) = entry
    if rname == obj_row_name {
      // Standard MPS convention: RHS on objective row is subtracted (-val)
      obj_offset = -val
    } else {
      let r_idx = lookup_name(row_names, rname)
      if r_idx == -1 {
        return Err(UnknownRow(0, rname))
      }
      rhs_vec[r_idx] = val
    }
  }

  let l_rows = Array::make(m_rows, -@osqp.inf_bound)
  let u_rows = Array::make(m_rows, @osqp.inf_bound)
  for i in 0..<m_rows {
    let rt = row_types[i]
    if rt == "E" {
      l_rows[i] = rhs_vec[i]
      u_rows[i] = rhs_vec[i]
    } else if rt == "L" {
      l_rows[i] = -@osqp.inf_bound
      u_rows[i] = rhs_vec[i]
    } else if rt == "G" {
      l_rows[i] = rhs_vec[i]
      u_rows[i] = @osqp.inf_bound
    }
  }

  for entry in range_entries {
    let (rname, rval) = entry
    let r_idx = lookup_name(row_names, rname)
    if r_idx == -1 {
      return Err(UnknownRow(0, rname))
    }
    let rt = row_types[r_idx]
    let abs_r = rval.abs()
    if rt == "G" {
      u_rows[r_idx] = rhs_vec[r_idx] + abs_r
    } else if rt == "L" {
      l_rows[r_idx] = rhs_vec[r_idx] - abs_r
    } else if rt == "E" {
      if rval >= 0.0 {
        u_rows[r_idx] = rhs_vec[r_idx] + rval
      } else {
        l_rows[r_idx] = rhs_vec[r_idx] + rval
      }
    }
  }

  // Standard MPS default variable bounds: 0 <= x_j < +inf!
  let var_l = Array::make(n, 0.0)
  let var_u = Array::make(n, @osqp.inf_bound)
  for entry in bound_entries {
    let (btype, j, bval) = entry
    if btype == "LO" {
      var_l[j] = bval
    } else if btype == "UP" {
      if bval < 0.0 && var_l[j] == 0.0 {
        // MPS rule: UP < 0 without explicit LO implies -inf <= x <= bval
        var_l[j] = -@osqp.inf_bound
      }
      var_u[j] = bval
    } else if btype == "FX" {
      var_l[j] = bval
      var_u[j] = bval
    } else if btype == "FR" {
      var_l[j] = -@osqp.inf_bound
      var_u[j] = @osqp.inf_bound
    } else if btype == "MI" {
      var_l[j] = -@osqp.inf_bound
    } else if btype == "PL" {
      var_u[j] = @osqp.inf_bound
    } else if btype == "BV" {
      var_l[j] = 0.0
      var_u[j] = 1.0
    }
  }

  for j in 0..<n {
    if var_l[j] > -@osqp.inf_bound || var_u[j] < @osqp.inf_bound {
      let r = l_rows.length()
      a_trips.push(@csc.Triplet::new(r, j, 1.0))
      l_rows.push(var_l[j])
      u_rows.push(var_u[j])
    }
  }

  let p_trips : Array[@csc.Triplet] = []
  for qe in quad_entries {
    let (r, c, v) = qe
    p_trips.push(@csc.Triplet::new(r, c, v))
  }

  let p_mat = match @csc.CscMatrix::from_triplets(n, n, p_trips) {
    Ok(mat) => mat
    Err(_) =>
      return Err(
        ProblemInvalid(
          @osqp.InvalidProblemDimension("Failed to build QPS P matrix"),
        ),
      )
  }
  let a_mat = match @csc.CscMatrix::from_triplets(l_rows.length(), n, a_trips) {
    Ok(mat) => mat
    Err(_) =>
      return Err(
        ProblemInvalid(
          @osqp.InvalidProblemDimension("Failed to build QPS A matrix"),
        ),
      )
  }
  match @osqp.QpProblem::new(p_mat, q, a_mat, l_rows, u_rows) {
    Ok(prob) => Ok({ name, var_names, row_names, obj_offset, problem: prob, })
    Err(e) => Err(ProblemInvalid(e))
  }
}

///|
/// Serialize a `QpProblem` to free-format Maros-Meszaros `.qps` text.
pub fn export_qps(name : String, prob : @osqp.QpProblem) -> String {
  let sb = StringBuilder()
  let n = prob.q.length()
  let m = prob.l.length()
  sb.write_string("NAME          \{name}\n")
  sb.write_string("ROWS\n")
  sb.write_string(" N  OBJ\n")
  for i in 0..<m {
    let li = prob.l[i]
    let ui = prob.u[i]
    let rtype = if li > -@osqp.inf_bound && ui < @osqp.inf_bound {
      if (ui - li).abs() <= @osqp.eq_tol {
        "E"
      } else {
        "G"
      }
    } else if ui < @osqp.inf_bound {
      "L"
    } else {
      "G"
    }
    sb.write_string(" \{rtype}  R\{i}\n")
  }
  sb.write_string("COLUMNS\n")
  for j in 0..<n {
    if prob.q[j] != 0.0 {
      sb.write_string("    X\{j}  OBJ  \{prob.q[j]}\n")
    }
    for p in prob.a.col_ptr[j]..<prob.a.col_ptr[j + 1] {
      let r = prob.a.row_ind[p]
      let v = prob.a.values[p]
      sb.write_string("    X\{j}  R\{r}  \{v}\n")
    }
  }
  sb.write_string("RHS\n")
  for i in 0..<m {
    let li = prob.l[i]
    let ui = prob.u[i]
    if li > -@osqp.inf_bound && ui < @osqp.inf_bound {
      sb.write_string("    RHS1  R\{i}  \{li}\n")
    } else if ui < @osqp.inf_bound {
      sb.write_string("    RHS1  R\{i}  \{ui}\n")
    } else if li > -@osqp.inf_bound {
      sb.write_string("    RHS1  R\{i}  \{li}\n")
    }
  }
  let mut has_ranges = false
  for i in 0..<m {
    let li = prob.l[i]
    let ui = prob.u[i]
    if li > -@osqp.inf_bound &&
      ui < @osqp.inf_bound &&
      (ui - li).abs() > @osqp.eq_tol {
      if !has_ranges {
        sb.write_string("RANGES\n")
        has_ranges = true
      }
      sb.write_string("    RNG1  R\{i}  \{ui - li}\n")
    }
  }
  sb.write_string("BOUNDS\n")
  for j in 0..<n {
    sb.write_string(" FR BND1  X\{j}\n")
  }
  if prob.p.nnz() > 0 {
    sb.write_string("QUADOBJ\n")
    for j in 0..<n {
      for p in prob.p.col_ptr[j]..<prob.p.col_ptr[j + 1] {
        let i = prob.p.row_ind[p]
        if i <= j {
          sb.write_string("    X\{i}  X\{j}  \{prob.p.values[p]}\n")
        }
      }
    }
  }
  sb.write_string("ENDATA\n")
  sb.to_string()
}
