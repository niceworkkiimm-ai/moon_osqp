///|
/// Symmetric permutation `perm` of `[0, n)` where `new_index -> old_index` is
/// `perm[new_index]` and `old_index -> new_index` is `inv_perm[old_index]`.
#derive(Eq, Debug)
pub(all) struct Permutation {
  n : Int32
  perm : Array[Int32]
  inv_perm : Array[Int32]
}

///|
/// Construct the identity permutation of length `n`.
pub fn Permutation::identity(n : Int32) -> Permutation {
  let dim = if n < 0 { 0 } else { n }
  let perm = Array::make(dim, 0)
  let inv_perm = Array::make(dim, 0)
  for i in 0..<dim {
    perm[i] = i
    inv_perm[i] = i
  }
  { n: dim, perm, inv_perm, }
}

///|
/// Build and validate a `Permutation` from a `new -> old` index array.
pub fn Permutation::from_array(perm : Array[Int32]) -> Permutation? {
  let n = perm.length()
  let inv_perm = Array::make(n, -1)
  for new_i in 0..<n {
    let old_i = perm[new_i]
    if old_i < 0 || old_i >= n || inv_perm[old_i] != -1 {
      return None
    }
    inv_perm[old_i] = new_i
  }
  Some({ n, perm: perm.copy(), inv_perm, })
}

///|
/// Apply permutation `y[new_i] = x[perm[new_i]]`.
pub fn Permutation::permute_vec(
  self : Permutation,
  x : Array[Double],
) -> Array[Double] {
  let y = Array::make(self.n, 0.0)
  for new_i in 0..<self.n {
    y[new_i] = x[self.perm[new_i]]
  }
  y
}

///|
/// Apply inverse permutation `x[perm[new_i]] = y[new_i]`.
pub fn Permutation::unpermute_vec(
  self : Permutation,
  y : Array[Double],
) -> Array[Double] {
  let x = Array::make(self.n, 0.0)
  for new_i in 0..<self.n {
    x[self.perm[new_i]] = y[new_i]
  }
  x
}

///|
/// Compute the symmetric matrix bandwidth `max_{(i, j) : A_{i,j} != 0} |i - j|`.
pub fn symmetric_bandwidth(sym_upper : CscMatrix) -> Int32 {
  let mut bw = 0
  for j in 0..<sym_upper.ncols {
    for p in sym_upper.col_ptr[j]..<sym_upper.col_ptr[j + 1] {
      let i = sym_upper.row_ind[p]
      if sym_upper.values[p] != 0.0 {
        let diff = if j >= i { j - i } else { i - j }
        if diff > bw {
          bw = diff
        }
      }
    }
  }
  bw
}

///|
/// Permute an upper-triangular symmetric matrix `K` into `P * K * P^T`,
/// returning an upper-triangular CSC matrix with sorted rows.
pub fn permute_sym_upper(
  sym_upper : CscMatrix,
  perm : Permutation,
) -> CscMatrix {
  let n = sym_upper.ncols
  let triplets : Array[Triplet] = []
  for old_j in 0..<n {
    let new_j = perm.inv_perm[old_j]
    for p in sym_upper.col_ptr[old_j]..<sym_upper.col_ptr[old_j + 1] {
      let old_i = sym_upper.row_ind[p]
      if old_i <= old_j {
        let new_i = perm.inv_perm[old_i]
        let (r, c) = if new_i <= new_j {
          (new_i, new_j)
        } else {
          (new_j, new_i)
        }
        triplets.push({ row: r, col: c, value: sym_upper.values[p], })
      }
    }
  }
  match CscMatrix::from_triplets(n, n, triplets, drop_tol=-1.0) {
    Ok(m) => m
    Err(_) => CscMatrix::zeros(n, n)
  }
}

///|
/// Compute the Reverse Cuthill-McKee (RCM) fill- and bandwidth-reducing
/// permutation for a symmetric matrix stored in upper-triangular CSC form.
/// Uses the George-Liu pseudo-peripheral root heuristic per connected component.
pub fn rcm_ordering(sym_upper : CscMatrix) -> Permutation {
  let n = sym_upper.ncols
  if n <= 2 {
    return Permutation::identity(n)
  }
  // Build undirected adjacency list (excluding self-loops)
  let deg = Array::make(n, 0)
  for j in 0..<n {
    for p in sym_upper.col_ptr[j]..<sym_upper.col_ptr[j + 1] {
      let i = sym_upper.row_ind[p]
      if i < j {
        deg[i] = deg[i] + 1
        deg[j] = deg[j] + 1
      }
    }
  }
  let adj_ptr = Array::make(n + 1, 0)
  for i in 0..<n {
    adj_ptr[i + 1] = adj_ptr[i] + deg[i]
  }
  let adj = Array::make(adj_ptr[n], 0)
  let cursor = adj_ptr.copy()
  for j in 0..<n {
    for p in sym_upper.col_ptr[j]..<sym_upper.col_ptr[j + 1] {
      let i = sym_upper.row_ind[p]
      if i < j {
        adj[cursor[i]] = j
        cursor[i] = cursor[i] + 1
        adj[cursor[j]] = i
        cursor[j] = cursor[j] + 1
      }
    }
  }
  // Pre-sort each vertex's neighbors by ascending degree
  for v in 0..<n {
    let start = adj_ptr[v]
    let end = adj_ptr[v + 1]
    for i in (start + 1)..<end {
      let key = adj[i]
      let key_deg = deg[key]
      let mut k = i
      while k > start &&
            (
              deg[adj[k - 1]] > key_deg ||
              (deg[adj[k - 1]] == key_deg && adj[k - 1] > key)
            ) {
        adj[k] = adj[k - 1]
        k = k - 1
      }
      adj[k] = key
    }
  }

  let visited = Array::make(n, false)
  let dist = Array::make(n, -1)
  let bfs_q = Array::make(n, 0)
  let cm_order : Array[Int32] = []

  // Helper: George-Liu pseudo-peripheral vertex search inside unvisited component
  for seed_scan in 0..<n {
    if visited[seed_scan] {
      continue
    }
    // Pick unvisited vertex of minimum degree starting from seed_scan
    let mut root = seed_scan
    for u in seed_scan..<n {
      if !visited[u] && deg[u] < deg[root] {
        root = u
      }
    }
    // George-Liu climbing (bounded to 6 BFS sweeps)
    let mut improved = true
    let mut climb_steps = 0
    let mut root_ecc = 0
    while improved && climb_steps < 6 {
      improved = false
      climb_steps = climb_steps + 1
      // Run level-set BFS from root
      let mut q_head = 0
      let mut q_tail = 0
      bfs_q[q_tail] = root
      q_tail = q_tail + 1
      dist[root] = 0
      let mut max_d = 0
      while q_head < q_tail {
        let u = bfs_q[q_head]
        q_head = q_head + 1
        let du = dist[u]
        if du > max_d {
          max_d = du
        }
        for p in adj_ptr[u]..<adj_ptr[u + 1] {
          let w = adj[p]
          if !visited[w] && dist[w] == -1 {
            dist[w] = du + 1
            bfs_q[q_tail] = w
            q_tail = q_tail + 1
          }
        }
      }
      // Find minimum-degree vertex in the farthest level
      let mut best_far = -1
      for idx in 0..<q_tail {
        let u = bfs_q[idx]
        if dist[u] == max_d {
          if best_far == -1 || deg[u] < deg[best_far] {
            best_far = u
          }
        }
        dist[u] = -1
      }
      if climb_steps == 1 {
        root_ecc = max_d
      }
      if best_far != -1 && max_d > root_ecc {
        root = best_far
        root_ecc = max_d
        improved = true
      } else if climb_steps == 1 && best_far != -1 && best_far != root {
        root = best_far
        improved = true
      }
    }

    // Cuthill-McKee BFS traversal from pseudo-peripheral root
    let comp_start = cm_order.length()
    visited[root] = true
    cm_order.push(root)
    let mut head = comp_start
    while head < cm_order.length() {
      let u = cm_order[head]
      head = head + 1
      for p in adj_ptr[u]..<adj_ptr[u + 1] {
        let w = adj[p]
        if !visited[w] {
          visited[w] = true
          cm_order.push(w)
        }
      }
    }
    // Reverse this connected component (RCM)
    let mut l = comp_start
    let mut r = cm_order.length() - 1
    while l < r {
      let tmp = cm_order[l]
      cm_order[l] = cm_order[r]
      cm_order[r] = tmp
      l = l + 1
      r = r - 1
    }
  }

  match Permutation::from_array(cm_order) {
    Some(p) => p
    None => Permutation::identity(n)
  }
}
