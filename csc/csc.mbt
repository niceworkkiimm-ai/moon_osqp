///|
/// Coordinate (COO) triplet `(row, col, value)` for sparse matrix assembly.
#derive(Eq, Debug)
pub(all) struct Triplet {
  row : Int32
  col : Int32
  value : Double
}

///|
/// Construct a `Triplet`.
pub fn Triplet::new(row : Int32, col : Int32, value : Double) -> Triplet {
  { row, col, value, }
}

///|
/// Structural and numerical validation errors for sparse CSC operations.
#derive(Eq, Debug)
pub(all) enum CscError {
  InvalidDimensions(Int32, Int32)
  IndexOutOfBounds(Int32, Int32, Int32, Int32)
  InvalidColPtrLength(Int32, Int32)
  InvalidColPtrBounds(Int32, Int32)
  NonMonotonicColPtr(Int32, Int32, Int32)
  UnsortedOrDuplicateRow(Int32, Int32, Int32)
  DimensionMismatch(String)
  NotSymmetric(Int32, Int32, Double, Double)
}

///|
/// Compressed Sparse Column (CSC) matrix of dimensions `nrows x ncols`.
///
/// Invariants:
/// - `nrows >= 0`, `ncols >= 0`
/// - `col_ptr.length() == ncols + 1`
/// - `col_ptr[0] == 0` and `col_ptr[ncols] == row_ind.length() == values.length()`
/// - For each column `j`, `col_ptr[j] <= col_ptr[j + 1]`
/// - Row indices within `col_ptr[j]..col_ptr[j + 1]` are strictly increasing in `[0, nrows)`
#derive(Eq, Debug)
pub(all) struct CscMatrix {
  nrows : Int32
  ncols : Int32
  col_ptr : Array[Int32]
  row_ind : Array[Int32]
  values : Array[Double]
}

///|
/// Validate raw CSC arrays and return a checked `CscMatrix`.
pub fn CscMatrix::validate(
  nrows : Int32,
  ncols : Int32,
  col_ptr : Array[Int32],
  row_ind : Array[Int32],
  values : Array[Double],
) -> Result[CscMatrix, CscError] {
  if nrows < 0 || ncols < 0 {
    return Err(InvalidDimensions(nrows, ncols))
  }
  if col_ptr.length() != ncols + 1 {
    return Err(InvalidColPtrLength(col_ptr.length(), ncols + 1))
  }
  let nnz = values.length()
  if row_ind.length() != nnz {
    return Err(
      DimensionMismatch("row_ind and values must have identical lengths"),
    )
  }
  if col_ptr[0] != 0 || col_ptr[ncols] != nnz {
    return Err(InvalidColPtrBounds(col_ptr[0], col_ptr[ncols]))
  }
  for j in 0..<ncols {
    let start = col_ptr[j]
    let end = col_ptr[j + 1]
    if start > end {
      return Err(NonMonotonicColPtr(j, start, end))
    }
    let mut prev = -1
    for p in start..<end {
      let r = row_ind[p]
      if r < 0 || r >= nrows {
        return Err(IndexOutOfBounds(r, j, nrows, ncols))
      }
      if r <= prev {
        return Err(UnsortedOrDuplicateRow(j, prev, r))
      }
      prev = r
    }
  }
  Ok({ nrows, ncols, col_ptr, row_ind, values, })
}

///|
/// Create an empty `nrows x ncols` sparse matrix with zero non-zeros.
pub fn CscMatrix::zeros(nrows : Int32, ncols : Int32) -> CscMatrix {
  let r = if nrows < 0 { 0 } else { nrows }
  let c = if ncols < 0 { 0 } else { ncols }
  {
    nrows: r,
    ncols: c,
    col_ptr: Array::make(c + 1, 0),
    row_ind: [],
    values: [],
  }
}

///|
/// Create an `n x n` sparse identity matrix.
pub fn CscMatrix::identity(n : Int32) -> CscMatrix {
  let dim = if n < 0 { 0 } else { n }
  let col_ptr = Array::make(dim + 1, 0)
  let row_ind = Array::make(dim, 0)
  let values = Array::make(dim, 1.0)
  for i in 0..<dim {
    col_ptr[i] = i
    row_ind[i] = i
  }
  col_ptr[dim] = dim
  { nrows: dim, ncols: dim, col_ptr, row_ind, values, }
}

///|
/// Create a square diagonal matrix from a diagonal slice.
pub fn CscMatrix::diagonal(diag : Array[Double]) -> CscMatrix {
  let n = diag.length()
  let col_ptr = Array::make(n + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for i in 0..<n {
    col_ptr[i] = values.length()
    row_ind.push(i)
    values.push(diag[i])
  }
  col_ptr[n] = values.length()
  { nrows: n, ncols: n, col_ptr, row_ind, values, }
}

///|
/// Assemble a `CscMatrix` from unsorted COO triplets, summing duplicates and
/// filtering entries with `value.abs() <= drop_tol` (when `drop_tol >= 0.0`).
/// Pass `drop_tol = -1.0` to retain explicit structural zeros.
pub fn CscMatrix::from_triplets(
  nrows : Int32,
  ncols : Int32,
  triplets : Array[Triplet],
  drop_tol~ : Double = 0.0,
) -> Result[CscMatrix, CscError] {
  if nrows < 0 || ncols < 0 {
    return Err(InvalidDimensions(nrows, ncols))
  }
  if ncols == 0 || triplets.length() == 0 {
    return Ok(CscMatrix::zeros(nrows, ncols))
  }
  let col_counts = Array::make(ncols, 0)
  for t in triplets {
    if t.row < 0 || t.row >= nrows || t.col < 0 || t.col >= ncols {
      return Err(IndexOutOfBounds(t.row, t.col, nrows, ncols))
    }
    col_counts[t.col] = col_counts[t.col] + 1
  }
  let bucket_ptr = Array::make(ncols + 1, 0)
  for j in 0..<ncols {
    bucket_ptr[j + 1] = bucket_ptr[j] + col_counts[j]
  }
  let total = triplets.length()
  let sorted_rows = Array::make(total, 0)
  let sorted_vals = Array::make(total, 0.0)
  let write_pos = Array::make(ncols, 0)
  for j in 0..<ncols {
    write_pos[j] = bucket_ptr[j]
  }
  for t in triplets {
    let pos = write_pos[t.col]
    sorted_rows[pos] = t.row
    sorted_vals[pos] = t.value
    write_pos[t.col] = pos + 1
  }
  let col_ptr = Array::make(ncols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<ncols {
    col_ptr[j] = values.length()
    let start = bucket_ptr[j]
    let end = bucket_ptr[j + 1]
    if start < end {
      // Insertion/shell sort within column j by row index
      let len = end - start
      let mut gap = len / 2
      while gap > 0 {
        for i in (start + gap)..<end {
          let r_tmp = sorted_rows[i]
          let v_tmp = sorted_vals[i]
          let mut k = i
          while k >= start + gap && sorted_rows[k - gap] > r_tmp {
            sorted_rows[k] = sorted_rows[k - gap]
            sorted_vals[k] = sorted_vals[k - gap]
            k = k - gap
          }
          sorted_rows[k] = r_tmp
          sorted_vals[k] = v_tmp
        }
        gap = gap / 2
      }
      let mut cur_row = sorted_rows[start]
      let mut cur_val = sorted_vals[start]
      for p in (start + 1)..<end {
        if sorted_rows[p] == cur_row {
          cur_val = cur_val + sorted_vals[p]
        } else {
          if drop_tol < 0.0 || cur_val.abs() > drop_tol {
            row_ind.push(cur_row)
            values.push(cur_val)
          }
          cur_row = sorted_rows[p]
          cur_val = sorted_vals[p]
        }
      }
      if drop_tol < 0.0 || cur_val.abs() > drop_tol {
        row_ind.push(cur_row)
        values.push(cur_val)
      }
    }
  }
  col_ptr[ncols] = values.length()
  Ok({ nrows, ncols, col_ptr, row_ind, values, })
}

///|
/// Build a `CscMatrix` from a row-major dense flat array of length `nrows * ncols`.
pub fn CscMatrix::from_dense(
  nrows : Int32,
  ncols : Int32,
  dense_row_major : Array[Double],
  drop_tol~ : Double = 0.0,
) -> Result[CscMatrix, CscError] {
  if nrows < 0 || ncols < 0 {
    return Err(InvalidDimensions(nrows, ncols))
  }
  if dense_row_major.length() != nrows * ncols {
    return Err(
      DimensionMismatch("dense_row_major length does not equal nrows * ncols"),
    )
  }
  let col_ptr = Array::make(ncols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<ncols {
    col_ptr[j] = values.length()
    for i in 0..<nrows {
      let v = dense_row_major[i * ncols + j]
      if drop_tol < 0.0 || v.abs() > drop_tol {
        row_ind.push(i)
        values.push(v)
      }
    }
  }
  col_ptr[ncols] = values.length()
  Ok({ nrows, ncols, col_ptr, row_ind, values, })
}

///|
/// Number of stored structural non-zeros.
pub fn CscMatrix::nnz(self : CscMatrix) -> Int32 {
  self.values.length()
}

///|
/// Deep copy of a `CscMatrix`.
pub fn CscMatrix::clone(self : CscMatrix) -> CscMatrix {
  {
    nrows: self.nrows,
    ncols: self.ncols,
    col_ptr: self.col_ptr.copy(),
    row_ind: self.row_ind.copy(),
    values: self.values.copy(),
  }
}

///|
/// Look up `(row, col)` entry in `O(log(col_nnz))` time using binary search.
pub fn CscMatrix::get(self : CscMatrix, row : Int32, col : Int32) -> Double {
  if row < 0 || row >= self.nrows || col < 0 || col >= self.ncols {
    return 0.0
  }
  let mut lo = self.col_ptr[col]
  let mut hi = self.col_ptr[col + 1] - 1
  while lo <= hi {
    let mid = lo + (hi - lo) / 2
    let r = self.row_ind[mid]
    if r == row {
      return self.values[mid]
    } else if r < row {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  0.0
}

///|
/// Convert to a row-major dense array of size `nrows * ncols`.
pub fn CscMatrix::to_dense(self : CscMatrix) -> Array[Double] {
  let out = Array::make(self.nrows * self.ncols, 0.0)
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      out[i * self.ncols + j] = self.values[p]
    }
  }
  out
}

///|
/// Compute the transpose `A^T` in `O(nrows + ncols + nnz)` time.
pub fn CscMatrix::transpose(self : CscMatrix) -> CscMatrix {
  let nnz = self.values.length()
  let t_col_ptr = Array::make(self.nrows + 1, 0)
  for p in 0..<nnz {
    let r = self.row_ind[p]
    t_col_ptr[r + 1] = t_col_ptr[r + 1] + 1
  }
  for i in 0..<self.nrows {
    t_col_ptr[i + 1] = t_col_ptr[i] + t_col_ptr[i + 1]
  }
  let next_pos = t_col_ptr.copy()
  let t_row_ind = Array::make(nnz, 0)
  let t_values = Array::make(nnz, 0.0)
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let r = self.row_ind[p]
      let dst = next_pos[r]
      t_row_ind[dst] = j
      t_values[dst] = self.values[p]
      next_pos[r] = dst + 1
    }
  }
  {
    nrows: self.ncols,
    ncols: self.nrows,
    col_ptr: t_col_ptr,
    row_ind: t_row_ind,
    values: t_values,
  }
}

///|
/// Verify symmetry of a square matrix within `sym_tol` and extract its upper
/// triangle (`row <= col`). If the matrix already stores only upper-triangular
/// entries, pass `assume_upper = true` or use `extract_upper_unchecked`.
pub fn CscMatrix::to_upper_triangular(
  self : CscMatrix,
  sym_tol~ : Double = 1.0e-9,
) -> Result[CscMatrix, CscError] {
  if self.nrows != self.ncols {
    return Err(DimensionMismatch("symmetric matrix must be square"))
  }
  // Check whether any strict lower-triangular entry exists
  let mut has_lower = false
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      if self.row_ind[p] > j && self.values[p].abs() > sym_tol {
        has_lower = true
        break
      }
    }
    if has_lower {
      break
    }
  }
  if has_lower {
    for j in 0..<self.ncols {
      for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
        let i = self.row_ind[p]
        let vij = self.values[p]
        let vji = self.get(j, i)
        let scale = 1.0 +
          (if vij.abs() > vji.abs() { vij.abs() } else { vji.abs() })
        if (vij - vji).abs() > sym_tol * scale {
          return Err(NotSymmetric(i, j, vij, vji))
        }
      }
    }
  }
  Ok(self.extract_upper_unchecked())
}

///|
/// Extract entries with `row <= col` without checking lower-triangle symmetry.
pub fn CscMatrix::extract_upper_unchecked(self : CscMatrix) -> CscMatrix {
  let col_ptr = Array::make(self.ncols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<self.ncols {
    col_ptr[j] = values.length()
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      if i <= j {
        row_ind.push(i)
        values.push(self.values[p])
      }
    }
  }
  col_ptr[self.ncols] = values.length()
  { nrows: self.nrows, ncols: self.ncols, col_ptr, row_ind, values, }
}

///|
/// Compute `out = A * x` in-place (zero allocation).
pub fn CscMatrix::matvec(
  self : CscMatrix,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  for i in 0..<self.nrows {
    out[i] = 0.0
  }
  for j in 0..<self.ncols {
    let xj = x[j]
    if xj != 0.0 {
      for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
        let i = self.row_ind[p]
        out[i] = out[i] + self.values[p] * xj
      }
    }
  }
}

///|
/// Allocate and return `A * x`.
pub fn CscMatrix::matvec_alloc(
  self : CscMatrix,
  x : Array[Double],
) -> Array[Double] {
  let out = Array::make(self.nrows, 0.0)
  self.matvec(x, out)
  out
}

///|
/// Generalized sparse matrix-vector accumulate: `y = alpha * A * x + beta * y`.
pub fn CscMatrix::matvec_add(
  self : CscMatrix,
  alpha : Double,
  x : Array[Double],
  beta : Double,
  y : Array[Double],
) -> Unit {
  if beta == 0.0 {
    for i in 0..<self.nrows {
      y[i] = 0.0
    }
  } else if beta != 1.0 {
    for i in 0..<self.nrows {
      y[i] = beta * y[i]
    }
  }
  if alpha == 0.0 {
    return
  }
  for j in 0..<self.ncols {
    let axj = alpha * x[j]
    if axj != 0.0 {
      for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
        let i = self.row_ind[p]
        y[i] = y[i] + self.values[p] * axj
      }
    }
  }
}

///|
/// Compute `out = A^T * x` in-place (zero allocation).
pub fn CscMatrix::tmatvec(
  self : CscMatrix,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  for j in 0..<self.ncols {
    let mut acc = 0.0
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      acc = acc + self.values[p] * x[self.row_ind[p]]
    }
    out[j] = acc
  }
}

///|
/// Allocate and return `A^T * x`.
pub fn CscMatrix::tmatvec_alloc(
  self : CscMatrix,
  x : Array[Double],
) -> Array[Double] {
  let out = Array::make(self.ncols, 0.0)
  self.tmatvec(x, out)
  out
}

///|
/// Generalized transpose accumulate: `y = alpha * A^T * x + beta * y`.
pub fn CscMatrix::tmatvec_add(
  self : CscMatrix,
  alpha : Double,
  x : Array[Double],
  beta : Double,
  y : Array[Double],
) -> Unit {
  for j in 0..<self.ncols {
    let mut acc = 0.0
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      acc = acc + self.values[p] * x[self.row_ind[p]]
    }
    let prev = if beta == 0.0 { 0.0 } else { beta * y[j] }
    y[j] = prev + alpha * acc
  }
}

///|
/// Compute `out = P * x` where `self` stores ONLY the upper triangle (`row <= col`)
/// of a symmetric matrix `P`.
pub fn CscMatrix::sym_upper_matvec(
  self : CscMatrix,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  for i in 0..<self.nrows {
    out[i] = 0.0
  }
  for j in 0..<self.ncols {
    let xj = x[j]
    let mut diag_and_lower_acc = 0.0
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      let v = self.values[p]
      if i < j {
        out[i] = out[i] + v * xj
        diag_and_lower_acc = diag_and_lower_acc + v * x[i]
      } else if i == j {
        out[j] = out[j] + v * xj
      }
    }
    out[j] = out[j] + diag_and_lower_acc
  }
}

///|
/// Allocate and return `P * x` for upper-triangular symmetric `P`.
pub fn CscMatrix::sym_upper_matvec_alloc(
  self : CscMatrix,
  x : Array[Double],
) -> Array[Double] {
  let out = Array::make(self.nrows, 0.0)
  self.sym_upper_matvec(x, out)
  out
}

///|
/// Evaluate the quadratic form `x^T * P * x` in one allocation-free pass
/// over upper-triangular symmetric `P`.
pub fn CscMatrix::quad_form_sym_upper(
  self : CscMatrix,
  x : Array[Double],
) -> Double {
  let mut sum = 0.0
  for j in 0..<self.ncols {
    let xj = x[j]
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      let v = self.values[p]
      if i == j {
        sum = sum + v * xj * xj
      } else if i < j {
        sum = sum + 2.0 * v * x[i] * xj
      }
    }
  }
  sum
}

///|
/// Maximum absolute entry `max_{i,j} |A_{i,j}|`.
pub fn CscMatrix::inf_norm(self : CscMatrix) -> Double {
  let mut m = 0.0
  for v in self.values {
    let a = v.abs()
    if a > m {
      m = a
    }
  }
  m
}

///|
/// Frobenius norm `sqrt(sum_{i,j} A_{i,j}^2)`.
pub fn CscMatrix::frobenius_norm(self : CscMatrix) -> Double {
  let mut s = 0.0
  for v in self.values {
    s = s + v * v
  }
  s.sqrt()
}

///|
/// Infinity norm (maximum absolute element) of each column of `A`.
pub fn CscMatrix::col_inf_norms(self : CscMatrix) -> Array[Double] {
  let norms = Array::make(self.ncols, 0.0)
  for j in 0..<self.ncols {
    let mut m = 0.0
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let a = self.values[p].abs()
      if a > m {
        m = a
      }
    }
    norms[j] = m
  }
  norms
}

///|
/// Infinity norm (maximum absolute element) of each row of `A`.
pub fn CscMatrix::row_inf_norms(self : CscMatrix) -> Array[Double] {
  let norms = Array::make(self.nrows, 0.0)
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let r = self.row_ind[p]
      let a = self.values[p].abs()
      if a > norms[r] {
        norms[r] = a
      }
    }
  }
  norms
}

///|
/// Column (= row) infinity norms of a symmetric matrix stored in upper triangle.
pub fn CscMatrix::sym_upper_col_inf_norms(self : CscMatrix) -> Array[Double] {
  let norms = Array::make(self.ncols, 0.0)
  for j in 0..<self.ncols {
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      if i <= j {
        let a = self.values[p].abs()
        if a > norms[j] {
          norms[j] = a
        }
        if a > norms[i] {
          norms[i] = a
        }
      }
    }
  }
  norms
}

///|
/// Scale all entries in-place: `A <- scalar * A`.
pub fn CscMatrix::scale_in_place(self : CscMatrix, scalar : Double) -> Unit {
  for p in 0..<self.values.length() {
    self.values[p] = self.values[p] * scalar
  }
}

///|
/// Left/right diagonal scaling in-place: `A <- diag(row_scale) * A * diag(col_scale)`.
pub fn CscMatrix::scale_rows_cols_in_place(
  self : CscMatrix,
  row_scale : Array[Double],
  col_scale : Array[Double],
) -> Unit {
  for j in 0..<self.ncols {
    let cj = col_scale[j]
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      self.values[p] = self.values[p] * row_scale[i] * cj
    }
  }
}

///|
/// Congruence scaling in-place on upper-triangular symmetric `P <- D * P * D`.
pub fn CscMatrix::scale_sym_upper_in_place(
  self : CscMatrix,
  d_scale : Array[Double],
) -> Unit {
  for j in 0..<self.ncols {
    let dj = d_scale[j]
    for p in self.col_ptr[j]..<self.col_ptr[j + 1] {
      let i = self.row_ind[p]
      self.values[p] = self.values[p] * d_scale[i] * dj
    }
  }
}

///|
/// Vertical concatenation `[top; bottom]` of two matrices with equal `ncols`.
pub fn CscMatrix::vstack(
  top : CscMatrix,
  bottom : CscMatrix,
) -> Result[CscMatrix, CscError] {
  if top.ncols != bottom.ncols {
    return Err(DimensionMismatch("vstack requires equal column counts"))
  }
  let ncols = top.ncols
  let col_ptr = Array::make(ncols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<ncols {
    col_ptr[j] = values.length()
    for p in top.col_ptr[j]..<top.col_ptr[j + 1] {
      row_ind.push(top.row_ind[p])
      values.push(top.values[p])
    }
    for p in bottom.col_ptr[j]..<bottom.col_ptr[j + 1] {
      row_ind.push(top.nrows + bottom.row_ind[p])
      values.push(bottom.values[p])
    }
  }
  col_ptr[ncols] = values.length()
  Ok({ nrows: top.nrows + bottom.nrows, ncols, col_ptr, row_ind, values, })
}

///|
/// Horizontal concatenation `[left, right]` of two matrices with equal `nrows`.
pub fn CscMatrix::hstack(
  left : CscMatrix,
  right : CscMatrix,
) -> Result[CscMatrix, CscError] {
  if left.nrows != right.nrows {
    return Err(DimensionMismatch("hstack requires equal row counts"))
  }
  let ncols = left.ncols + right.ncols
  let col_ptr = Array::make(ncols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  for j in 0..<left.ncols {
    col_ptr[j] = values.length()
    for p in left.col_ptr[j]..<left.col_ptr[j + 1] {
      row_ind.push(left.row_ind[p])
      values.push(left.values[p])
    }
  }
  for j in 0..<right.ncols {
    col_ptr[left.ncols + j] = values.length()
    for p in right.col_ptr[j]..<right.col_ptr[j + 1] {
      row_ind.push(right.row_ind[p])
      values.push(right.values[p])
    }
  }
  col_ptr[ncols] = values.length()
  Ok({ nrows: left.nrows, ncols, col_ptr, row_ind, values, })
}

///|
/// Block-diagonal assembly `diag(blocks[0], blocks[1], ...)`.
pub fn CscMatrix::block_diag(blocks : Array[CscMatrix]) -> CscMatrix {
  let mut total_rows = 0
  let mut total_cols = 0
  for b in blocks {
    total_rows = total_rows + b.nrows
    total_cols = total_cols + b.ncols
  }
  let col_ptr = Array::make(total_cols + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  let mut row_offset = 0
  let mut col_offset = 0
  for b in blocks {
    for j in 0..<b.ncols {
      col_ptr[col_offset + j] = values.length()
      for p in b.col_ptr[j]..<b.col_ptr[j + 1] {
        row_ind.push(row_offset + b.row_ind[p])
        values.push(b.values[p])
      }
    }
    row_offset = row_offset + b.nrows
    col_offset = col_offset + b.ncols
  }
  col_ptr[total_cols] = values.length()
  { nrows: total_rows, ncols: total_cols, col_ptr, row_ind, values, }
}

///|
/// Sparse matrix-matrix product `C = A * B` via Gustavson's column-wise sparse
/// accumulator (SPA).
pub fn CscMatrix::matmul(
  a : CscMatrix,
  b : CscMatrix,
  drop_tol~ : Double = 0.0,
) -> Result[CscMatrix, CscError] {
  if a.ncols != b.nrows {
    return Err(DimensionMismatch("matmul requires a.ncols == b.nrows"))
  }
  let m = a.nrows
  let n = b.ncols
  let col_ptr = Array::make(n + 1, 0)
  let row_ind : Array[Int32] = []
  let values : Array[Double] = []
  let marker = Array::make(m, -1)
  let acc = Array::make(m, 0.0)
  let touched : Array[Int32] = []
  for j in 0..<n {
    col_ptr[j] = values.length()
    touched.clear()
    for pb in b.col_ptr[j]..<b.col_ptr[j + 1] {
      let k = b.row_ind[pb]
      let bkj = b.values[pb]
      for pa in a.col_ptr[k]..<a.col_ptr[k + 1] {
        let i = a.row_ind[pa]
        if marker[i] != j {
          marker[i] = j
          acc[i] = a.values[pa] * bkj
          touched.push(i)
        } else {
          acc[i] = acc[i] + a.values[pa] * bkj
        }
      }
    }
    // Sort touched row indices in ascending order
    touched.sort()
    for i in touched {
      let v = acc[i]
      if drop_tol < 0.0 || v.abs() > drop_tol {
        row_ind.push(i)
        values.push(v)
      }
    }
  }
  col_ptr[n] = values.length()
  Ok({ nrows: m, ncols: n, col_ptr, row_ind, values, })
}
