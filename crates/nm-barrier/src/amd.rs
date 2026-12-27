//! Approximate Minimum Degree (AMD) fill-reducing ordering for symmetric sparse patterns.
//!
//! Implements the Amestoy-Davis-Duff quotient-graph AMD algorithm with:
//! - Dense-row isolation (inspired by `lab-native-hsl` P99Hybrid / Davis threshold),
//! - Element absorption and external approximate degree updates,
//! - Supervariable (mass) detection via adjacency hashing,
//! - O(1) degree-bucket priority queue.

use std::time::Instant;

use crate::deadline_exceeded;

const EMPTY: usize = usize::MAX;

/// Computes a fill-reducing permutation `perm` of `0..n` for a symmetric adjacency graph.
///
/// `adj[i]` contains off-diagonal neighbors of vertex `i` (`u != i`).
/// Returns `perm` where `perm[new_pos] = old_vertex`.
pub fn amd_order(n: usize, adj: &[Vec<u32>]) -> Vec<usize> {
    amd_order_with_deadline(n, adj, None).expect("unbounded AMD ordering cannot time out")
}

/// Deadline-aware variant of [`amd_order`]. Returns `None` if `deadline` expires before completion.
pub fn amd_order_with_deadline(
    n: usize,
    adj: &[Vec<u32>],
    deadline: Option<Instant>,
) -> Option<Vec<usize>> {
    if n == 0 {
        return Some(Vec::new());
    }
    if n <= 2 {
        return Some((0..n).collect());
    }
    if deadline_exceeded(deadline) {
        return None;
    }

    // 1. Detect dense rows to isolate at the end (prevents dense rows from making AMD O(n^2)).
    let dense_thr = compute_dense_threshold(n, adj);

    let mut is_dense = vec![false; n];
    let mut n_dense = 0usize;
    for i in 0..n {
        if adj[i].len() > dense_thr {
            is_dense[i] = true;
            n_dense += 1;
        }
    }

    // If nearly everything is dense, natural ordering is already optimal.
    if n_dense + 2 >= n {
        return Some((0..n).collect());
    }

    // 2. Quotient graph data structures.
    // Every vertex i in 0..n is either:
    //   - an active principal variable (`nv[i] > 0`, `status = Active`),
    //   - an eliminated element (`is_elem[i] = true`, `elem_vars[i]` holds its live variables),
    //   - absorbed into another supervariable (`nv[i] == 0`, `parent[i] = principal`),
    //   - or dense (`is_dense[i] = true`, eliminated last).
    let mut var_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut var_elems: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut elem_vars: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut is_elem = vec![false; n];
    let mut absorbed_elem = vec![false; n];
    let mut nv = vec![1usize; n]; // supervariable mass (0 if non-principal or eliminated)
    let mut parent = vec![EMPTY; n]; // assembly / supervariable tree parent
    let mut degree = vec![0usize; n];

    // Degree buckets (doubly-linked list per degree `0..n`).
    let mut head = vec![EMPTY; n];
    let mut next = vec![EMPTY; n];
    let mut prev = vec![EMPTY; n];
    let mut in_bucket = vec![false; n];

    let mut perm = Vec::with_capacity(n);
    let mut min_deg = n;

    for i in 0..n {
        if (i & 255) == 0 && deadline_exceeded(deadline) {
            return None;
        }
        if is_dense[i] {
            nv[i] = 0;
            continue;
        }
        // Keep only non-dense neighbors in initial variable adjacency list.
        let list = &mut var_adj[i];
        list.reserve(adj[i].len());
        for &nb in &adj[i] {
            let u = nb as usize;
            if u != i && !is_dense[u] {
                list.push(nb);
            }
        }
        let d = list.len();
        degree[i] = d;
        if d == 0 {
            // Isolated vertex: eliminate immediately!
            nv[i] = 0;
            perm.push(i);
        } else {
            bucket_insert(i, d.min(n - 1), &mut head, &mut next, &mut prev, &mut in_bucket);
            if d < min_deg {
                min_deg = d;
            }
        }
    }

    let n_sparse_total = n - n_dense;
    let mut n_elim = perm.len();

    // Timestamp workspace for O(nnz) set union and external degree computation.
    let mut mark_var = vec![0u32; n];
    let mut stamp_var = 1u32;
    let mut w_elem = vec![0i64; n]; // |L_e \ L_p| during pivot elimination
    let mut elem_len = vec![0usize; n]; // sum of nv[v] for v in elem_vars[e]
    let mut elem_mark = vec![0u32; n];
    let mut stamp_elem = 1u32;

    // Hash table for supervariable amalgamation.
    let mut hash_head = vec![EMPTY; n];
    let mut hash_next = vec![EMPTY; n];
    let mut hash_key = vec![0usize; n];
    let mut used_hashes: Vec<usize> = Vec::new();
    let mut touched_elems: Vec<u32> = Vec::new();
    let mut pivot_reach: Vec<u32> = Vec::new();

    // Scratch for checking indistinguishable supervariables.
    let mut check_mark = vec![0u32; n];
    let mut stamp_check = 1u32;
    let mut elem_check_mark = vec![0u32; n];
    let mut stamp_elem_check = 1u32;

    let mut elim_steps = 0usize;
    while n_elim < n_sparse_total {
        if (elim_steps & 63) == 0 && deadline_exceeded(deadline) {
            return None;
        }
        elim_steps += 1;
        // Find minimum non-empty degree bucket.
        while min_deg < n && head[min_deg] == EMPTY {
            min_deg += 1;
        }
        if min_deg >= n {
            break;
        }
        let p = head[min_deg];
        bucket_remove(p, min_deg, &mut head, &mut next, &mut prev, &mut in_bucket);

        let nv_p = nv[p];
        debug_assert!(nv_p > 0);
        // Mark p as an element and record its mass in the permutation later via supervariable tree.
        nv[p] = 0;
        is_elem[p] = true;
        n_elim += nv_p;

        // 3. Build reachability list L_p = (var_adj[p] U union_{e in var_elems[p]} elem_vars[e]) \ {p}.
        stamp_var = next_stamp(stamp_var, &mut mark_var);
        mark_var[p] = stamp_var;
        pivot_reach.clear();

        let p_vars = core::mem::take(&mut var_adj[p]);
        for &v_u32 in &p_vars {
            let v = v_u32 as usize;
            if nv[v] > 0 && mark_var[v] != stamp_var {
                mark_var[v] = stamp_var;
                pivot_reach.push(v_u32);
            }
        }

        let p_elems = core::mem::take(&mut var_elems[p]);
        for &e_u32 in &p_elems {
            let e = e_u32 as usize;
            if absorbed_elem[e] {
                continue;
            }
            absorbed_elem[e] = true;
            parent[e] = p;
            let evs = core::mem::take(&mut elem_vars[e]);
            for &v_u32 in &evs {
                let v = v_u32 as usize;
                if nv[v] > 0 && mark_var[v] != stamp_var {
                    mark_var[v] = stamp_var;
                    pivot_reach.push(v_u32);
                }
            }
        }

        // Compute total supervariable mass of L_p.
        let mut lp_mass = 0usize;
        for &v_u32 in &pivot_reach {
            lp_mass += nv[v_u32 as usize];
        }
        elem_len[p] = lp_mass;

        // 4. Compute |L_e \ L_p| for every live element `e` adjacent to any `v in L_p`.
        stamp_elem = next_stamp(stamp_elem, &mut elem_mark);
        touched_elems.clear();

        for &v_u32 in &pivot_reach {
            let v = v_u32 as usize;
            let mass_v = nv[v] as i64;
            // Remove absorbed elements from var_elems[v] in place while updating w_elem.
            let mut write_idx = 0usize;
            let ve = &mut var_elems[v];
            for read_idx in 0..ve.len() {
                let e_u32 = ve[read_idx];
                let e = e_u32 as usize;
                if absorbed_elem[e] {
                    continue;
                }
                ve[write_idx] = e_u32;
                write_idx += 1;
                if elem_mark[e] != stamp_elem {
                    elem_mark[e] = stamp_elem;
                    w_elem[e] = elem_len[e] as i64;
                    touched_elems.push(e_u32);
                }
                w_elem[e] -= mass_v;
            }
            ve.truncate(write_idx);
        }

        // 5. Update variable adjacency, approximate degrees, and hash buckets for all `v in L_p`.
        used_hashes.clear();
        let remaining_sparse = n_sparse_total.saturating_sub(n_elim);

        for &v_u32 in &pivot_reach {
            let v = v_u32 as usize;

            // Remove v from its old degree bucket.
            if in_bucket[v] {
                let old_d = degree[v].min(n - 1);
                bucket_remove(v, old_d, &mut head, &mut next, &mut prev, &mut in_bucket);
            }

            // Prune dead/marked variables from var_adj[v] and count external variable mass.
            let mut ext_var_mass = 0usize;
            let mut h: usize = p; // new element p is always in v's element list
            let va = &mut var_adj[v];
            let mut write_idx = 0usize;
            for read_idx in 0..va.len() {
                let u_u32 = va[read_idx];
                let u = u_u32 as usize;
                if nv[u] > 0 && mark_var[u] != stamp_var {
                    va[write_idx] = u_u32;
                    write_idx += 1;
                    ext_var_mass += nv[u];
                    h = h.wrapping_add(u);
                }
            }
            va.truncate(write_idx);

            // Sum external element degrees |L_e \ L_p| and drop any element whose external mass is 0.
            let mut ext_elem_mass = 0usize;
            let ve = &mut var_elems[v];
            let mut e_write = 0usize;
            for read_idx in 0..ve.len() {
                let e_u32 = ve[read_idx];
                let e = e_u32 as usize;
                if absorbed_elem[e] {
                    continue;
                }
                let we = w_elem[e];
                if we <= 0 {
                    // Element e is a subset of L_p: absorb it into p.
                    absorbed_elem[e] = true;
                    parent[e] = p;
                    elem_vars[e].clear();
                    continue;
                }
                ve[e_write] = e_u32;
                e_write += 1;
                ext_elem_mass += we as usize;
                h = h.wrapping_add(e);
            }
            ve.truncate(e_write);
            ve.push(p as u32);

            // Approximate external degree (Amestoy-Davis-Duff formula).
            let d_old = degree[v];
            let d_cur = lp_mass.saturating_sub(nv[v]);
            let d_approx = ext_var_mass + ext_elem_mass + d_cur;
            let d_bound = d_old.saturating_add(d_cur);
            let new_d = d_approx
                .min(d_bound)
                .min(remaining_sparse.saturating_sub(nv[v]));
            degree[v] = new_d;

            // Insert into hash bucket for supervariable amalgamation.
            let hb = h % n;
            hash_key[v] = hb;
            if hash_head[hb] == EMPTY {
                used_hashes.push(hb);
            }
            hash_next[v] = hash_head[hb];
            hash_head[hb] = v;
        }

        // 6. Supervariable amalgamation: merge vertices in the same hash bucket with identical
        //    `(var_adj, var_elems)` lists.
        for &hb in &used_hashes {
            let mut u = hash_head[hb];
            while u != EMPTY {
                if nv[u] > 0 {
                    let u_var_len = var_adj[u].len();
                    let u_el_len = var_elems[u].len();
                    let mut prev_w = u;
                    let mut w = hash_next[u];
                    let mut stamped = false;

                    while w != EMPTY {
                        let w_next = hash_next[w];
                        if nv[w] > 0
                            && var_adj[w].len() == u_var_len
                            && var_elems[w].len() == u_el_len
                        {
                            if !stamped {
                                stamp_check = next_stamp(stamp_check, &mut check_mark);
                                for &x in &var_adj[u] {
                                    check_mark[x as usize] = stamp_check;
                                }
                                if u_el_len > 1 {
                                    stamp_elem_check =
                                        next_stamp(stamp_elem_check, &mut elem_check_mark);
                                    for &e in &var_elems[u] {
                                        elem_check_mark[e as usize] = stamp_elem_check;
                                    }
                                }
                                stamped = true;
                            }
                            let mut same = true;
                            for &x in &var_adj[w] {
                                if check_mark[x as usize] != stamp_check {
                                    same = false;
                                    break;
                                }
                            }
                            if same && u_el_len > 1 {
                                // Check element lists match in O(deg) via timestamp array.
                                let mut el_same = true;
                                for &e in &var_elems[w] {
                                    if elem_check_mark[e as usize] != stamp_elem_check {
                                        el_same = false;
                                        break;
                                    }
                                }
                                same = el_same;
                            }
                            if same {
                                // Merge supervariable w into u!
                                let mass_w = nv[w];
                                nv[u] += mass_w;
                                nv[w] = 0;
                                parent[w] = u;
                                degree[u] = degree[u].saturating_sub(mass_w);
                                var_adj[w].clear();
                                var_elems[w].clear();
                                hash_next[prev_w] = w_next;
                                w = w_next;
                                continue;
                            }
                        }
                        prev_w = w;
                        w = w_next;
                    }
                }
                u = hash_next[u];
            }
            hash_head[hb] = EMPTY;
        }

        // 7. Keep only surviving principal variables in `elem_vars[p]` and re-insert into buckets.
        let mut keep = 0usize;
        for read_idx in 0..pivot_reach.len() {
            let v_u32 = pivot_reach[read_idx];
            let v = v_u32 as usize;
            if nv[v] > 0 {
                pivot_reach[keep] = v_u32;
                keep += 1;
                let d = degree[v].min(n - 1);
                bucket_insert(v, d, &mut head, &mut next, &mut prev, &mut in_bucket);
                if d < min_deg {
                    min_deg = d;
                }
            }
        }
        pivot_reach.truncate(keep);
        elem_vars[p] = pivot_reach.clone();
    }

    // 8. Reconstruct the full ordering from the assembly / supervariable forest.
    //    First emit already-eliminated isolated vertices (already in `perm`).
    let mut emitted = vec![false; n];
    for &v in &perm {
        emitted[v] = true;
    }

    // Build separate element-child and absorbed-supervariable-child lists for the assembly forest.
    // Every element child `e` (`is_elem[e]`) MUST be eliminated BEFORE principal `u` and ALL of
    // `u`'s absorbed supervariables (`!is_elem[w]`), otherwise emitting a high-degree absorbed
    // supervariable before `u`'s low-degree element children causes catastrophic clique fill-in!
    let mut elem_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut sv_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots: Vec<usize> = Vec::new();
    for i in 0..n {
        if emitted[i] || is_dense[i] {
            continue;
        }
        let p = parent[i];
        if p == EMPTY {
            roots.push(i);
        } else if is_elem[i] {
            elem_children[p].push(i);
        } else {
            sv_children[p].push(i);
        }
    }

    // Postorder traversal of assembly forest: for each element `u`, first traverse all
    // element children `elem_children[u]`, then emit `u` immediately followed by all
    // transitively absorbed supervariables in `sv_children` so supernodes stay contiguous!
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n);
    let mut sv_stack: Vec<usize> = Vec::new();
    for &r in roots.iter().rev() {
        stack.push((r, false));
    }
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            if !emitted[u] {
                emitted[u] = true;
                perm.push(u);
                sv_stack.clear();
                for &sv in sv_children[u].iter().rev() {
                    sv_stack.push(sv);
                }
                while let Some(w) = sv_stack.pop() {
                    if !emitted[w] {
                        emitted[w] = true;
                        perm.push(w);
                        for &sv2 in sv_children[w].iter().rev() {
                            sv_stack.push(sv2);
                        }
                    }
                }
            }
        } else {
            stack.push((u, true));
            for &ch in elem_children[u].iter().rev() {
                stack.push((ch, false));
            }
        }
    }

    // Emit any remaining sparse vertices (defensive) then dense vertices at the end.
    for i in 0..n {
        if !emitted[i] && !is_dense[i] {
            emitted[i] = true;
            perm.push(i);
        }
    }
    for i in 0..n {
        if !emitted[i] {
            emitted[i] = true;
            perm.push(i);
        }
    }

    debug_assert_eq!(perm.len(), n);
    Some(perm)
}

/// Computes the dense-row cutoff threshold inspired by `lab-native-hsl` P99Hybrid
/// and Davis AMD (`max(16, 10 * sqrt(n))`).
fn compute_dense_threshold(n: usize, adj: &[Vec<u32>]) -> usize {
    let sqrt_thr = ((10.0 * (n as f64).sqrt()) as usize).max(16);
    if n < 64 {
        return n;
    }
    // Approximate 99th percentile degree in O(n) via small log-bucket or direct sample.
    let mut degs: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let idx99 = (n * 99) / 100;
    let (_, p99, _) = degs.select_nth_unstable(idx99);
    let p99_thr = ((*p99 as f64) * 3.5).max(32.0) as usize;
    sqrt_thr.min(p99_thr).max(16).min(n / 2)
}

#[inline]
fn next_stamp(stamp: u32, marks: &mut [u32]) -> u32 {
    if stamp == u32::MAX {
        marks.fill(0);
        1
    } else {
        stamp + 1
    }
}

#[inline]
fn bucket_insert(
    v: usize,
    deg: usize,
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    in_bucket: &mut [bool],
) {
    let old_head = head[deg];
    next[v] = old_head;
    prev[v] = EMPTY;
    if old_head != EMPTY {
        prev[old_head] = v;
    }
    head[deg] = v;
    in_bucket[v] = true;
}

#[inline]
fn bucket_remove(
    v: usize,
    deg: usize,
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    in_bucket: &mut [bool],
) {
    let p = prev[v];
    let nx = next[v];
    if p != EMPTY {
        next[p] = nx;
    } else {
        head[deg] = nx;
    }
    if nx != EMPTY {
        prev[nx] = p;
    }
    prev[v] = EMPTY;
    next[v] = EMPTY;
    in_bucket[v] = false;
}
