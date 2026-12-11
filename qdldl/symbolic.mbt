///|
/// Errors encountered during symbolic or numeric quasi-definite `LDL^T` factorization.
#derive(Eq, Debug)
pub(all) enum QdldlError {
  NotSquare(Int32, Int32)
  NotUpperTriangular(Int32, Int32)
  MissingDiagonal(Int32)
  ZeroPivot(Int32)
  DimensionMismatch(String)
}

///|
/// Immutable symbolic elimination-tree and sparsity-pattern analysis for a
/// symmetric `n x n` matrix `K` stored in upper-triangular CSC form.
#derive(Eq, Debug)
pub(all) struct SymbolicLdl {
  n : Int32
  etree : Array[Int32]
  lnz : Array[Int32]
  lp : Array[Int32]
  sum_lnz : Int32
}

///|
/// Compute the elimination tree (`etree`) and exact column non-zero counts
/// (`lnz`, `lp`) of the unit lower-triangular factor `L` in `K = L * D * L^T`.
///
/// Requires `k_upper` to be square and upper-triangular (`row <= col`) with
/// every diagonal entry structurally present as the final entry of its column.
pub fn compute_symbolic(
  k_upper : @csc.CscMatrix,
) -> Result[SymbolicLdl, QdldlError] {
  if k_upper.nrows != k_upper.ncols {
    return Err(NotSquare(k_upper.nrows, k_upper.ncols))
  }
  let n = k_upper.ncols
  let etree = Array::make(n, -1)
  let lnz = Array::make(n, 0)
  let work = Array::make(n, -1)

  for j in 0..<n {
    let start = k_upper.col_ptr[j]
    let end = k_upper.col_ptr[j + 1]
    for p in start..<end {
      if k_upper.row_ind[p] > j {
        return Err(NotUpperTriangular(k_upper.row_ind[p], j))
      }
    }
    if start == end || k_upper.row_ind[end - 1] != j {
      return Err(MissingDiagonal(j))
    }
    work[j] = j
    for p in start..<(end - 1) {
      let mut i = k_upper.row_ind[p]
      while work[i] != j {
        if etree[i] == -1 {
          etree[i] = j
        }
        lnz[i] = lnz[i] + 1
        let next_i = etree[i]
        work[i] = j
        i = next_i
      }
    }
  }

  let lp = Array::make(n + 1, 0)
  for j in 0..<n {
    lp[j + 1] = lp[j] + lnz[j]
  }
  Ok({ n, etree, lnz, lp, sum_lnz: lp[n], })
}
