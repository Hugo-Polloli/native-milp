//! Proves ZERO heap allocations occur in the hot FTRAN, BTRAN, and steady-state FT update loops.

use nm_lu::{CscMatrix, LuConfig, LuFactor, LuWorkspace};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn test_zero_allocations_in_hot_ftran_btran_and_ft_loops() {
    let m = 500usize;
    let block = 10usize;
    let mut triplets = Vec::with_capacity(m * 5);
    let mut seed: u64 = 123456789;
    let mut next_f64 = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    for blk in 0..(m / block) {
        let base = blk * block;
        for j in 0..block {
            triplets.push((base + j, base + j, 5.0));
            let i1 = (j + 1) % block;
            let i2 = (j + 3) % block;
            triplets.push((base + i1, base + j, 0.4 * next_f64()));
            triplets.push((base + i2, base + j, 0.3 * next_f64()));
        }
        if blk + 1 < m / block {
            triplets.push((base + block, base + block - 1, 0.1));
        }
    }

    let b = CscMatrix::from_triplets(m, m, &triplets);
    let mut lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut work = LuWorkspace::new(m);
    let mut v_work = LuWorkspace::new(m);

    let rhs_dense: Vec<f64> = (0..m).map(|i| (i as f64 * 0.01).sin()).collect();
    let mut out_dense = vec![0.0; m];
    let rhs_idx = [3u32, 47, 199];
    let rhs_val = [1.5, -0.75, 2.0];

    // Begin strict zero-allocation tracking across FT updates AND FTRAN/BTRAN!
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for step in 0..20 {
        let col = step * 17 % m;
        let blk_base = (col / block) * block;
        let r1 = col as u32;
        let r2 = (blk_base + (col + 2) % block) as u32;
        if step % 2 == 0 {
            lu.update(col, &[r1, r2], &[4.5, 0.25], &mut work).unwrap();
        } else {
            lu.ftran_l_sparse(&[r1, r2], &[4.5, 0.25], &mut v_work);
            lu.ftran_u_from_v(&v_work, &mut work);
            lu.update_ft_with_v(col, &v_work, &mut work).unwrap();
        }
    }

    for it in 0..1000 {
        lu.ftran_unit(it % m, 1.0, &mut work);
        lu.btran_unit(it % m, 1.0, &mut work);
        lu.ftran_l_unit(it % m, -1.0, &mut v_work);
        lu.ftran_u_from_v(&v_work, &mut work);
        lu.ftran_sparse(&rhs_idx, &rhs_val, &mut work);
        lu.btran_sparse(&rhs_idx, &rhs_val, &mut work);
    }

    for _ in 0..100 {
        lu.ftran_dense(&rhs_dense, &mut out_dense, &mut work);
        lu.btran_dense(&rhs_dense, &mut out_dense, &mut work);
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations in hot FTRAN/BTRAN/FT loops, observed {allocs}"
    );
}
