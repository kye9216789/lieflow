use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use lieflow_core::{SE3, SO3};

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING.with(|active| active.set(true));
    f();
    COUNTING.with(|active| active.set(false));
    ALLOC_COUNT.with(Cell::get)
}

#[test]
fn positive_control_detects_heap_allocation() {
    let allocs = count_allocations(|| {
        let b = black_box(Box::new(42u64));
        let mut v = Vec::with_capacity(16);
        v.push(*b);
        black_box(v);
    });
    assert!(
        allocs >= 2,
        "expected positive control allocations, got {allocs}"
    );
}

#[test]
fn phase1_so3_and_se3_zero_allocations() {
    let omega1 = black_box([0.3, -0.5, 0.7]);
    let omega2 = black_box([-0.2, 0.4, -0.6]);
    let xi1 = black_box([1.0, -2.0, 0.5, 0.3, -0.5, 0.7]);
    let xi2 = black_box([-0.4, 0.8, 1.2, -0.2, 0.4, -0.6]);
    let p = black_box([1.5, -0.5, 2.25]);

    let allocs = count_allocations(|| {
        let r0 = SO3::identity();
        let r1 = SO3::exp(&omega1).unwrap();
        let r2 = SO3::from_quaternion(1.0, 0.2, -0.3, 0.4).unwrap();
        let m1 = r1.to_matrix();
        let r1_m = SO3::from_matrix(&m1).unwrap();
        let _q = black_box(r1_m.quaternion());
        let r12 = r1.compose(&r2);
        let r_inv = r12.inverse();
        let _rp = black_box(r12.act(&p));
        let _hat = black_box(SO3::hat(&omega1));
        let _vee = black_box(SO3::vee(&_hat));
        let _log = black_box(r12.log());
        let _ad = black_box(r12.adjoint());
        let _jl = black_box(SO3::left_jacobian(&omega1).unwrap());
        let _jr = black_box(SO3::right_jacobian(&omega1).unwrap());
        let _jl_inv = black_box(SO3::left_jacobian_inv(&omega1).unwrap());
        let _jr_inv = black_box(SO3::right_jacobian_inv(&omega1).unwrap());
        let _rp_r = black_box(r1.rplus(&omega2).unwrap());
        let _rm_r = black_box(r2.rminus(&r1));
        let _lp_r = black_box(SO3::lplus(&omega2, &r1).unwrap());
        let _lm_r = black_box(r2.lminus(&r1));
        let _j_cl = black_box(r1.jacobian_compose_lhs(&r2));
        let _j_cr = black_box(SO3::jacobian_compose_rhs());
        let _j_inv = black_box(r_inv.jacobian_inverse());
        let _j_ar = black_box(r1.jacobian_act_rot(&p));
        let _j_ap = black_box(r1.jacobian_act_point());
        let _j_rpl = black_box(SO3::jacobian_rplus_lhs(&omega2).unwrap());
        let _j_rpr = black_box(SO3::jacobian_rplus_rhs(&omega2).unwrap());
        let _j_rml = black_box(r2.jacobian_rminus_lhs(&r1).unwrap());
        let _j_rmr = black_box(r2.jacobian_rminus_rhs(&r1).unwrap());
        let _j_lpl = black_box(SO3::jacobian_lplus_lhs(&omega2).unwrap());
        let _j_lpr = black_box(SO3::jacobian_lplus_rhs(&omega2).unwrap());
        let _j_lml = black_box(r2.jacobian_lminus_lhs(&r1).unwrap());
        let _j_lmr = black_box(r2.jacobian_lminus_rhs(&r1).unwrap());
        let _err = black_box(SO3::from_quaternion(0.0, 0.0, 0.0, 0.0));

        let t0 = SE3::identity();
        let t1 = SE3::exp(&xi1).unwrap();
        let t2 = SE3::from_rot_trans(r0, [1.0, 2.0, 3.0]).unwrap();
        let tm = t1.to_matrix();
        let t1_m = SE3::from_matrix(&tm).unwrap();
        let _tr = black_box(t1_m.rotation());
        let _tt = black_box(t1_m.translation());
        let t12 = t1.compose(&t2);
        let t_inv = t12.inverse();
        let _tp = black_box(t12.act(&p));
        let _that = black_box(SE3::hat(&xi1));
        let _tvee = black_box(SE3::vee(&_that));
        let _tlog = black_box(t12.log().unwrap());
        let _tad = black_box(t12.adjoint());
        let _tjl = black_box(SE3::left_jacobian(&xi1).unwrap());
        let _tjr = black_box(SE3::right_jacobian(&xi1).unwrap());
        let _tjl_inv = black_box(SE3::left_jacobian_inv(&xi1).unwrap());
        let _tjr_inv = black_box(SE3::right_jacobian_inv(&xi1).unwrap());
        let _trp = black_box(t0.rplus(&xi2).unwrap());
        let _trm = black_box(t2.rminus(&t1).unwrap());
        let _tlp = black_box(SE3::lplus(&xi2, &t1).unwrap());
        let _tlm = black_box(t2.lminus(&t1).unwrap());
        let _tj_cl = black_box(t1.jacobian_compose_lhs(&t2));
        let _tj_cr = black_box(SE3::jacobian_compose_rhs());
        let _tj_inv = black_box(t_inv.jacobian_inverse());
        let _tj_at = black_box(t1.jacobian_act_transform(&p));
        let _tj_ap = black_box(t1.jacobian_act_point());
        let _tj_rpl = black_box(SE3::jacobian_rplus_lhs(&xi2).unwrap());
        let _tj_rpr = black_box(SE3::jacobian_rplus_rhs(&xi2).unwrap());
        let _tj_rml = black_box(t2.jacobian_rminus_lhs(&t1).unwrap());
        let _tj_rmr = black_box(t2.jacobian_rminus_rhs(&t1).unwrap());
        let _tj_lpl = black_box(SE3::jacobian_lplus_lhs(&xi2).unwrap());
        let _tj_lpr = black_box(SE3::jacobian_lplus_rhs(&xi2).unwrap());
        let _tj_lml = black_box(t2.jacobian_lminus_lhs(&t1).unwrap());
        let _tj_lmr = black_box(t2.jacobian_lminus_rhs(&t1).unwrap());
    });

    assert_eq!(
        allocs, 0,
        "expected zero heap allocations, observed {allocs}"
    );
}
