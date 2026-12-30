use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use lieflow_core::{SE3Jet, SE3Spline, SO3Jet, SO3Spline, Side, SE3, SO3};
#[cfg(feature = "diff")]
use lieflow_core::{SE3JetCotangent, SO3JetCotangent};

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

#[test]
fn phase2_spline_evaluation_zero_allocations() {
    let params = [0.0, 0.13, 0.25, 0.41, 0.5, 0.67, 0.85, 1.0];

    for degree in 1..=5 {
        let count = degree + 5;
        let r_poses: Vec<SO3> = (0..count)
            .map(|i| {
                let f = i as f64 * 0.2;
                SO3::exp(&[0.3 * f.sin(), -0.4 * f.cos(), 0.25 * f]).unwrap()
            })
            .collect();
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let f = i as f64 * 0.3;
                SE3::from_rot_trans(r, [f, -0.5 * f, 0.2 * f]).unwrap()
            })
            .collect();

        let so3_sp = SO3Spline::uniform_clamped(degree, r_poses).unwrap();
        let se3_sp = SE3Spline::uniform_clamped(degree, t_poses).unwrap();
        let mut ws_r = so3_sp.workspace().unwrap();
        let mut ws_t = se3_sp.workspace().unwrap();

        let mut out_r_poses = [SO3::identity(); 8];
        let mut out_r_jets = [SO3Jet {
            pose: SO3::identity(),
            vel: [0.0; 3],
            acc: [0.0; 3],
            jerk: [0.0; 3],
        }; 8];
        let mut out_t_poses = [SE3::identity(); 8];
        let mut out_t_jets = [SE3Jet {
            pose: SE3::identity(),
            vel: [0.0; 6],
            acc: [0.0; 6],
            jerk: [0.0; 6],
        }; 8];

        let allocs = count_allocations(|| {
            for &u in &params {
                let _p_r = black_box(so3_sp.eval_with_workspace(u, &mut ws_r).unwrap());
                let _p_t = black_box(se3_sp.eval_with_workspace(u, &mut ws_t).unwrap());
                for order in 0..=3 {
                    let _j_rr = black_box(
                        so3_sp
                            .eval_jet_with_workspace(u, order, Side::Right, &mut ws_r)
                            .unwrap(),
                    );
                    let _j_rl = black_box(
                        so3_sp
                            .eval_jet_with_workspace(u, order, Side::Left, &mut ws_r)
                            .unwrap(),
                    );
                    let _j_tr = black_box(
                        se3_sp
                            .eval_jet_with_workspace(u, order, Side::Right, &mut ws_t)
                            .unwrap(),
                    );
                    let _j_tl = black_box(
                        se3_sp
                            .eval_jet_with_workspace(u, order, Side::Left, &mut ws_t)
                            .unwrap(),
                    );
                    let _s_r = black_box((
                        _j_rr.spatial_vel(),
                        _j_rr.spatial_acc(),
                        _j_rr.spatial_jerk(),
                        _j_rr.time_derivatives(1.2, -0.3, 0.4),
                    ));
                    let _s_t = black_box((
                        _j_tr.spatial_vel(),
                        _j_tr.spatial_acc(),
                        _j_tr.spatial_jerk(),
                        _j_tr.time_derivatives(1.2, -0.3, 0.4),
                    ));
                }
                let _e_r = black_box(so3_sp.eval(u).unwrap());
                let _e_t = black_box(se3_sp.eval(u).unwrap());
                let _ej_r = black_box(so3_sp.eval_jet(u, 3).unwrap());
                let _ej_t = black_box(se3_sp.eval_jet(u, 3).unwrap());
            }
            so3_sp
                .eval_jets_batch_with_workspace_into(&params, 3, &mut out_r_jets, &mut ws_r)
                .unwrap();
            se3_sp
                .eval_jets_batch_with_workspace_into(&params, 3, &mut out_t_jets, &mut ws_t)
                .unwrap();
            so3_sp.eval_batch_into(&params, &mut out_r_poses).unwrap();
            se3_sp.eval_batch_into(&params, &mut out_t_poses).unwrap();
            so3_sp
                .eval_jets_batch_into(&params, 3, &mut out_r_jets)
                .unwrap();
            se3_sp
                .eval_jets_batch_into(&params, 3, &mut out_t_jets)
                .unwrap();
            black_box((&out_r_poses, &out_r_jets, &out_t_poses, &out_t_jets));
        });

        assert_eq!(
            allocs, 0,
            "degree {degree}: expected zero heap allocations, observed {allocs}"
        );
    }

    let high_deg = 18;
    let hi_poses: Vec<SE3> = (0..(high_deg + 3))
        .map(|i| {
            let f = i as f64 * 0.1;
            SE3::exp(&[f, -0.2 * f, 0.1 * f, 0.1 * f.sin(), 0.1 * f.cos(), 0.05 * f]).unwrap()
        })
        .collect();
    let hi_sp = SE3Spline::uniform_clamped(high_deg, hi_poses).unwrap();
    let mut hi_ws = hi_sp.workspace().unwrap();
    let mut hi_out = [SE3Jet {
        pose: SE3::identity(),
        vel: [0.0; 6],
        acc: [0.0; 6],
        jerk: [0.0; 6],
    }; 8];
    let hi_allocs = count_allocations(|| {
        hi_sp
            .eval_jets_batch_with_workspace_into(&params, 3, &mut hi_out, &mut hi_ws)
            .unwrap();
        black_box(&hi_out);
    });
    assert_eq!(
        hi_allocs, 0,
        "degree {high_deg} workspace path: expected zero heap allocations, observed {hi_allocs}"
    );

    for &p in &[17usize, 18, 34] {
        let count = p + 2;
        let r_poses: Vec<SO3> = (0..count)
            .map(|i| {
                let f = i as f64 * 0.05;
                SO3::exp(&[0.1 * f.sin(), -0.1 * f.cos(), 0.05 * f]).unwrap()
            })
            .collect();
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let f = i as f64 * 0.05;
                SE3::from_rot_trans(r, [f, -0.2 * f, 0.1 * f]).unwrap()
            })
            .collect();
        let sp_r = SO3Spline::uniform_clamped(p, r_poses).unwrap();
        let sp_t = SE3Spline::uniform_clamped(p, t_poses).unwrap();
        let mut ws_r = sp_r.workspace().unwrap();
        let mut ws_t = sp_t.workspace().unwrap();
        let left_allocs = count_allocations(|| {
            for order in 0..=3 {
                let _jr = black_box(
                    sp_r.eval_jet_with_workspace(0.5, order, Side::Left, &mut ws_r)
                        .unwrap(),
                );
                let _jt = black_box(
                    sp_t.eval_jet_with_workspace(0.5, order, Side::Left, &mut ws_t)
                        .unwrap(),
                );
            }
        });
        assert_eq!(
            left_allocs, 0,
            "degree {p} Side::Left interior knot: expected zero heap allocations, observed {left_allocs}"
        );
    }

    let full_mult_p = 18usize;
    let mut full_mult_knots = Vec::with_capacity(3 * (full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(0.0, full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(0.5, full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(1.0, full_mult_p + 1));
    let fm_count = 2 * (full_mult_p + 1);
    let fm_r_poses: Vec<SO3> = (0..fm_count)
        .map(|i| {
            let f = i as f64 * 0.04;
            SO3::exp(&[0.1 * f.sin(), -0.1 * f.cos(), 0.05 * f]).unwrap()
        })
        .collect();
    let fm_t_poses: Vec<SE3> = fm_r_poses
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64 * 0.04;
            SE3::from_rot_trans(r, [f, -0.2 * f, 0.1 * f]).unwrap()
        })
        .collect();
    let fm_sp_r = SO3Spline::new(full_mult_p, full_mult_knots.clone(), fm_r_poses).unwrap();
    let fm_sp_t = SE3Spline::new(full_mult_p, full_mult_knots, fm_t_poses).unwrap();
    let mut fm_ws_r = fm_sp_r.workspace().unwrap();
    let mut fm_ws_t = fm_sp_t.workspace().unwrap();
    let fm_allocs = count_allocations(|| {
        for &side in &[Side::Left, Side::Right] {
            for &u in &[0.25, 0.5] {
                for order in 0..=3 {
                    let _jr = black_box(
                        fm_sp_r
                            .eval_jet_with_workspace(u, order, side, &mut fm_ws_r)
                            .unwrap(),
                    );
                    let _jt = black_box(
                        fm_sp_t
                            .eval_jet_with_workspace(u, order, side, &mut fm_ws_t)
                            .unwrap(),
                    );
                }
            }
        }
    });
    assert_eq!(
        fm_allocs, 0,
        "degree {full_mult_p} full-multiplicity interior knot: expected zero heap allocations, observed {fm_allocs}"
    );

    let sub_u = 1e-310_f64;
    for &p in &[16usize, 17, 18, 34, 66] {
        let count = p + 2;
        let mut knots = Vec::with_capacity(2 * p + 3);
        knots.extend(std::iter::repeat_n(0.0, p + 1));
        knots.push(sub_u);
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let poses: Vec<SO3> = (0..count)
            .map(|i| SO3::exp(&[0.0, 0.0, 0.01 * i as f64]).unwrap())
            .collect();
        let sp = SO3Spline::new(p, knots, poses).unwrap();
        let mut ws = sp.workspace().unwrap();
        let sub_allocs = count_allocations(|| {
            let _j = black_box(
                sp.eval_jet_with_workspace(sub_u, 0, Side::Left, &mut ws)
                    .unwrap(),
            );
        });
        assert_eq!(
            sub_allocs, 0,
            "degree {p} subnormal span Side::Left order 0: expected zero heap allocations, observed {sub_allocs}"
        );
    }
}

#[cfg(feature = "diff")]
#[test]
fn phase3_diff_zero_allocations() {
    let params = [0.0, 0.13, 0.25, 0.41, 0.5, 0.67, 0.85, 1.0];

    for &degree in &[1usize, 2, 3, 4, 5, 18] {
        let count = degree + 5;
        let r_poses: Vec<SO3> = (0..count)
            .map(|i| {
                let f = i as f64 * 0.15;
                SO3::exp(&[0.25 * f.sin(), -0.3 * f.cos(), 0.2 * f]).unwrap()
            })
            .collect();
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let f = i as f64 * 0.2;
                SE3::from_rot_trans(r, [f, -0.4 * f, 0.25 * f]).unwrap()
            })
            .collect();

        let so3_sp = SO3Spline::uniform_clamped(degree, r_poses).unwrap();
        let se3_sp = SE3Spline::uniform_clamped(degree, t_poses).unwrap();
        let mut ws_r = so3_sp.diff_workspace().unwrap();
        let mut ws_t = se3_sp.diff_workspace().unwrap();

        let d_ctrl_r: Vec<[f64; 3]> = (0..count)
            .map(|i| [0.1 * (i as f64), -0.05, 0.08])
            .collect();
        let d_ctrl_t: Vec<[f64; 6]> = (0..count)
            .map(|i| [0.1 * (i as f64), -0.05, 0.08, 0.04, -0.03, 0.02])
            .collect();
        let cot_r = SO3JetCotangent {
            pose: [0.3, -0.2, 0.1],
            vel: [0.2, 0.4, -0.1],
            acc: [-0.1, 0.2, 0.3],
            jerk: [0.1, -0.3, 0.2],
        };
        let cot_t = SE3JetCotangent {
            pose: [0.3, -0.2, 0.1, 0.2, -0.1, 0.3],
            vel: [0.2, 0.4, -0.1, -0.2, 0.1, 0.2],
            acc: [-0.1, 0.2, 0.3, 0.1, 0.3, -0.2],
            jerk: [0.1, -0.3, 0.2, 0.2, -0.2, 0.1],
        };
        let cots_r = [cot_r; 8];
        let cots_t = [cot_t; 8];

        let mut bar_active_r = vec![[0.0; 3]; degree + 1];
        let mut bar_active_t = vec![[0.0; 6]; degree + 1];
        let mut jac_active_r = vec![[[0.0; 3]; 3]; degree + 1];
        let mut jac_active_t = vec![[[0.0; 6]; 6]; degree + 1];
        let mut batch_bar_ctrl_r = vec![[0.0; 3]; count];
        let mut batch_bar_ctrl_t = vec![[0.0; 6]; count];
        let mut batch_bar_u_r = [0.0; 8];
        let mut batch_bar_u_t = [0.0; 8];

        let allocs = count_allocations(|| {
            for &u in &params {
                for order in 0..=3 {
                    let _jvp_r = black_box(
                        so3_sp
                            .jvp_jet_with_workspace(
                                u,
                                order,
                                Side::Right,
                                &d_ctrl_r,
                                0.7,
                                &mut ws_r,
                            )
                            .unwrap(),
                    );
                    let _jvp_t = black_box(
                        se3_sp
                            .jvp_jet_with_workspace(
                                u,
                                order,
                                Side::Right,
                                &d_ctrl_t,
                                0.7,
                                &mut ws_t,
                            )
                            .unwrap(),
                    );
                    if degree <= 16 {
                        let _jvp_rs = black_box(so3_sp.jvp_jet(u, order, &d_ctrl_r, 0.7).unwrap());
                        let _jvp_ts = black_box(se3_sp.jvp_jet(u, order, &d_ctrl_t, 0.7).unwrap());
                    }
                    let _vjp_r = black_box(
                        so3_sp
                            .vjp_jet_active_with_workspace_into(
                                u,
                                order,
                                Side::Right,
                                &cot_r,
                                &mut bar_active_r,
                                &mut ws_r,
                            )
                            .unwrap(),
                    );
                    let _vjp_t = black_box(
                        se3_sp
                            .vjp_jet_active_with_workspace_into(
                                u,
                                order,
                                Side::Right,
                                &cot_t,
                                &mut bar_active_t,
                                &mut ws_t,
                            )
                            .unwrap(),
                    );
                    let _jj_r = black_box(
                        so3_sp
                            .jet_jacobians_active_with_workspace_into(
                                u,
                                order,
                                Side::Right,
                                &mut jac_active_r,
                                &mut ws_r,
                            )
                            .unwrap(),
                    );
                    let _jj_t = black_box(
                        se3_sp
                            .jet_jacobians_active_with_workspace_into(
                                u,
                                order,
                                Side::Right,
                                &mut jac_active_t,
                                &mut ws_t,
                            )
                            .unwrap(),
                    );
                }
                let _pj_r = black_box(
                    so3_sp
                        .pose_jacobian_active_with_workspace_into(
                            u,
                            Side::Right,
                            &mut jac_active_r,
                            &mut ws_r,
                        )
                        .unwrap(),
                );
                let _pj_t = black_box(
                    se3_sp
                        .pose_jacobian_active_with_workspace_into(
                            u,
                            Side::Right,
                            &mut jac_active_t,
                            &mut ws_t,
                        )
                        .unwrap(),
                );
            }
            for order in 0..=3 {
                so3_sp
                    .vjp_jets_batch_with_workspace_into(
                        &params,
                        order,
                        &cots_r,
                        &mut batch_bar_ctrl_r,
                        &mut batch_bar_u_r,
                        &mut ws_r,
                    )
                    .unwrap();
                se3_sp
                    .vjp_jets_batch_with_workspace_into(
                        &params,
                        order,
                        &cots_t,
                        &mut batch_bar_ctrl_t,
                        &mut batch_bar_u_t,
                        &mut ws_t,
                    )
                    .unwrap();
            }
            black_box((
                &bar_active_r,
                &bar_active_t,
                &jac_active_r,
                &jac_active_t,
                &batch_bar_ctrl_r,
                &batch_bar_ctrl_t,
                &batch_bar_u_r,
                &batch_bar_u_t,
            ));
        });

        assert_eq!(
            allocs, 0,
            "diff degree {degree}: expected zero heap allocations, observed {allocs}"
        );
    }

    let large_m = 320usize;
    let large_params: Vec<f64> = (0..large_m)
        .map(|i| i as f64 / (large_m - 1) as f64)
        .collect();
    let count = 8usize;
    let r_poses: Vec<SO3> = (0..count)
        .map(|i| {
            let f = i as f64 * 0.2;
            SO3::exp(&[0.25 * f.sin(), -0.3 * f.cos(), 0.2 * f]).unwrap()
        })
        .collect();
    let t_poses: Vec<SE3> = r_poses
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64 * 0.2;
            SE3::from_rot_trans(r, [f, -0.4 * f, 0.25 * f]).unwrap()
        })
        .collect();
    let so3_sp = SO3Spline::uniform_clamped(3, r_poses).unwrap();
    let se3_sp = SE3Spline::uniform_clamped(3, t_poses).unwrap();
    let mut ws_r = so3_sp.diff_workspace().unwrap();
    let mut ws_t = se3_sp.diff_workspace().unwrap();
    let cots_r = vec![
        SO3JetCotangent {
            pose: [0.3, -0.2, 0.1],
            vel: [0.2, 0.4, -0.1],
            acc: [-0.1, 0.2, 0.3],
            jerk: [0.1, -0.3, 0.2],
        };
        large_m
    ];
    let cots_t = vec![
        SE3JetCotangent {
            pose: [0.3, -0.2, 0.1, 0.2, -0.1, 0.3],
            vel: [0.2, 0.4, -0.1, -0.2, 0.1, 0.2],
            acc: [-0.1, 0.2, 0.3, 0.1, 0.3, -0.2],
            jerk: [0.1, -0.3, 0.2, 0.2, -0.2, 0.1],
        };
        large_m
    ];
    let mut out_ctrl_r = vec![[0.0; 3]; count];
    let mut out_u_r = vec![0.0; large_m];
    let mut out_ctrl_t = vec![[0.0; 6]; count];
    let mut out_u_t = vec![0.0; large_m];

    let large_allocs = count_allocations(|| {
        so3_sp
            .vjp_jets_batch_with_workspace_into(
                &large_params,
                3,
                &cots_r,
                &mut out_ctrl_r,
                &mut out_u_r,
                &mut ws_r,
            )
            .unwrap();
        se3_sp
            .vjp_jets_batch_with_workspace_into(
                &large_params,
                3,
                &cots_t,
                &mut out_ctrl_t,
                &mut out_u_t,
                &mut ws_t,
            )
            .unwrap();
        black_box((&out_ctrl_r, &out_u_r, &out_ctrl_t, &out_u_t));
    });
    assert_eq!(
        large_allocs, 0,
        "diff large batch m={large_m}: expected zero heap allocations, observed {large_allocs}"
    );

    let cot_r = SO3JetCotangent {
        pose: [0.3, -0.2, 0.1],
        vel: [0.2, 0.4, -0.1],
        acc: [-0.1, 0.2, 0.3],
        jerk: [0.1, -0.3, 0.2],
    };
    let cot_t = SE3JetCotangent {
        pose: [0.3, -0.2, 0.1, 0.2, -0.1, 0.3],
        vel: [0.2, 0.4, -0.1, -0.2, 0.1, 0.2],
        acc: [-0.1, 0.2, 0.3, 0.1, 0.3, -0.2],
        jerk: [0.1, -0.3, 0.2, 0.2, -0.2, 0.1],
    };

    for &p in &[17usize, 18, 34] {
        let n_ctrl = p + 2;
        let r_poses: Vec<SO3> = (0..n_ctrl)
            .map(|i| {
                let f = i as f64 * 0.05;
                SO3::exp(&[0.1 * f.sin(), -0.1 * f.cos(), 0.05 * f]).unwrap()
            })
            .collect();
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let f = i as f64 * 0.05;
                SE3::from_rot_trans(r, [f, -0.2 * f, 0.1 * f]).unwrap()
            })
            .collect();
        let sp_r = SO3Spline::uniform_clamped(p, r_poses).unwrap();
        let sp_t = SE3Spline::uniform_clamped(p, t_poses).unwrap();
        let mut ws_r = sp_r.diff_workspace().unwrap();
        let mut ws_t = sp_t.diff_workspace().unwrap();
        let d_ctrl_r = vec![[0.05, -0.03, 0.04]; n_ctrl];
        let d_ctrl_t = vec![[0.05, -0.03, 0.04, 0.02, -0.01, 0.03]; n_ctrl];
        let mut bar_r = vec![[0.0; 3]; p + 1];
        let mut bar_t = vec![[0.0; 6]; p + 1];

        let left_diff_allocs = count_allocations(|| {
            for order in 0..=3 {
                let _jvp_r = black_box(
                    sp_r.jvp_jet_with_workspace(0.5, order, Side::Left, &d_ctrl_r, 0.7, &mut ws_r)
                        .unwrap(),
                );
                let _jvp_t = black_box(
                    sp_t.jvp_jet_with_workspace(0.5, order, Side::Left, &d_ctrl_t, 0.7, &mut ws_t)
                        .unwrap(),
                );
                let _vjp_r = black_box(
                    sp_r.vjp_jet_active_with_workspace_into(
                        0.5,
                        order,
                        Side::Left,
                        &cot_r,
                        &mut bar_r,
                        &mut ws_r,
                    )
                    .unwrap(),
                );
                let _vjp_t = black_box(
                    sp_t.vjp_jet_active_with_workspace_into(
                        0.5,
                        order,
                        Side::Left,
                        &cot_t,
                        &mut bar_t,
                        &mut ws_t,
                    )
                    .unwrap(),
                );
            }
            black_box((&bar_r, &bar_t));
        });
        assert_eq!(
            left_diff_allocs, 0,
            "diff degree {p} Side::Left interior knot: expected zero heap allocations, observed {left_diff_allocs}"
        );
    }

    let full_mult_p = 18usize;
    let mut full_mult_knots = Vec::with_capacity(3 * (full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(0.0, full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(0.5, full_mult_p + 1));
    full_mult_knots.extend(std::iter::repeat_n(1.0, full_mult_p + 1));
    let fm_count = 2 * (full_mult_p + 1);
    let fm_r_poses: Vec<SO3> = (0..fm_count)
        .map(|i| {
            let f = i as f64 * 0.04;
            SO3::exp(&[0.1 * f.sin(), -0.1 * f.cos(), 0.05 * f]).unwrap()
        })
        .collect();
    let fm_t_poses: Vec<SE3> = fm_r_poses
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64 * 0.04;
            SE3::from_rot_trans(r, [f, -0.2 * f, 0.1 * f]).unwrap()
        })
        .collect();
    let fm_sp_r = SO3Spline::new(full_mult_p, full_mult_knots.clone(), fm_r_poses).unwrap();
    let fm_sp_t = SE3Spline::new(full_mult_p, full_mult_knots, fm_t_poses).unwrap();
    let mut fm_ws_r = fm_sp_r.diff_workspace().unwrap();
    let mut fm_ws_t = fm_sp_t.diff_workspace().unwrap();
    let fm_d_r = vec![[0.05, -0.03, 0.04]; fm_count];
    let fm_d_t = vec![[0.05, -0.03, 0.04, 0.02, -0.01, 0.03]; fm_count];
    let mut fm_bar_r = vec![[0.0; 3]; full_mult_p + 1];
    let mut fm_bar_t = vec![[0.0; 6]; full_mult_p + 1];

    let fm_diff_allocs = count_allocations(|| {
        for &side in &[Side::Left, Side::Right] {
            for &u in &[0.25, 0.5] {
                for order in 0..=3 {
                    let _jvp_r = black_box(
                        fm_sp_r
                            .jvp_jet_with_workspace(u, order, side, &fm_d_r, 0.7, &mut fm_ws_r)
                            .unwrap(),
                    );
                    let _jvp_t = black_box(
                        fm_sp_t
                            .jvp_jet_with_workspace(u, order, side, &fm_d_t, 0.7, &mut fm_ws_t)
                            .unwrap(),
                    );
                    let _vjp_r = black_box(
                        fm_sp_r
                            .vjp_jet_active_with_workspace_into(
                                u,
                                order,
                                side,
                                &cot_r,
                                &mut fm_bar_r,
                                &mut fm_ws_r,
                            )
                            .unwrap(),
                    );
                    let _vjp_t = black_box(
                        fm_sp_t
                            .vjp_jet_active_with_workspace_into(
                                u,
                                order,
                                side,
                                &cot_t,
                                &mut fm_bar_t,
                                &mut fm_ws_t,
                            )
                            .unwrap(),
                    );
                }
            }
        }
        black_box((&fm_bar_r, &fm_bar_t));
    });
    assert_eq!(
        fm_diff_allocs, 0,
        "diff degree {full_mult_p} full-multiplicity interior knot: expected zero heap allocations, observed {fm_diff_allocs}"
    );
}

#[test]
fn split_workspace_no_allocations() {
    let controls = (0..7)
        .map(|i| SE3::exp(&[i as f64, 0.2, 0.1, 0.2 * i as f64, -0.1, 0.05]).unwrap())
        .collect();
    let s = lieflow_core::SplitSE3Spline::uniform_clamped(3, controls).unwrap();
    let mut ws = s.workspace().unwrap();
    let mut out = [s.eval_jet(0.2, 3).unwrap(); 257];
    assert_eq!(
        count_allocations(|| {
            for frame in [
                lieflow_core::TwistFrame::Body,
                lieflow_core::TwistFrame::Spatial,
                lieflow_core::TwistFrame::World,
            ] {
                black_box(
                    s.eval_jet_with_workspace_in_frame(0.31, 3, Side::Right, frame, &mut ws)
                        .unwrap(),
                );
            }
        }),
        0
    );
    let u = [0.31; 257];
    assert_eq!(
        count_allocations(|| s
            .eval_jets_batch_with_workspace_into(&u, 3, &mut out, &mut ws)
            .unwrap()),
        0
    );
    #[cfg(feature = "diff")]
    {
        let mut dw = s.diff_workspace().unwrap();
        let d = [[0.02; 6]; 7];
        let mut g = [[0.; 6]; 7];
        let mut gu = [0.; 257];
        let mut bars = [SE3JetCotangent {
            vel: [0.5; 6],
            ..Default::default()
        }; 257];
        assert_eq!(
            count_allocations(|| {
                black_box(
                    s.jvp_jet_with_workspace(0.31, 3, Side::Right, &d, 0.3, &mut dw)
                        .unwrap(),
                );
                s.vjp_jets_batch_with_workspace_into(&u, 3, &bars, &mut g, &mut gu, &mut dw)
                    .unwrap();
            }),
            0
        );
        let saved = (g, gu);
        bars[256].jerk = [f64::MAX; 6];
        assert!(s
            .vjp_jets_batch_with_workspace_into(&u, 3, &bars, &mut g, &mut gu, &mut dw)
            .is_err());
        assert_eq!(saved, (g, gu));
    }
}
