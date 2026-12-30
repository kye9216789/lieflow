#![cfg(all(feature = "diff", feature = "linalg"))]

use std::f64::consts::PI;

use lieflow_core::{FitOptions, LieError, SE3Spline, SO3Spline, Side, SE3, SO3};

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }

    fn vec3(&mut self, scale: f64) -> [f64; 3] {
        [
            self.uniform(-scale, scale),
            self.uniform(-scale, scale),
            self.uniform(-scale, scale),
        ]
    }

    fn vec6(&mut self, trans_scale: f64, rot_scale: f64) -> [f64; 6] {
        [
            self.uniform(-trans_scale, trans_scale),
            self.uniform(-trans_scale, trans_scale),
            self.uniform(-trans_scale, trans_scale),
            self.uniform(-rot_scale, rot_scale),
            self.uniform(-rot_scale, rot_scale),
            self.uniform(-rot_scale, rot_scale),
        ]
    }
}

fn vec3_norm(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec6_norm(v: &[f64; 6]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn linspace(a: f64, b: f64, count: usize) -> Vec<f64> {
    if count == 1 {
        return vec![0.5 * (a + b)];
    }
    (0..count)
        .map(|i| {
            let t = i as f64 / (count - 1) as f64;
            if i == count - 1 {
                b
            } else {
                a + t * (b - a)
            }
        })
        .collect()
}

fn make_so3_chain(rng: &mut Rng64, n: usize, step_scale: f64) -> Vec<SO3> {
    let mut poses = Vec::with_capacity(n);
    let mut cur = SO3::exp(&rng.vec3(0.4)).unwrap();
    poses.push(cur);
    for _ in 1..n {
        cur = cur.rplus(&rng.vec3(step_scale)).unwrap();
        poses.push(cur);
    }
    poses
}

fn make_se3_chain(rng: &mut Rng64, n: usize, trans_step: f64, rot_step: f64) -> Vec<SE3> {
    let mut poses = Vec::with_capacity(n);
    let mut cur = SE3::exp(&rng.vec6(0.5, 0.35)).unwrap();
    poses.push(cur);
    for _ in 1..n {
        cur = cur.rplus(&rng.vec6(trans_step, rot_step)).unwrap();
        poses.push(cur);
    }
    poses
}

fn build_nonuniform_knots(degree: usize, num_ctrl: usize, rng: &mut Rng64) -> Vec<f64> {
    let internal = num_ctrl - degree - 1;
    let mut knots = Vec::with_capacity(num_ctrl + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    let mut acc = 0.0;
    let mut gaps = Vec::with_capacity(internal + 1);
    for _ in 0..=internal {
        let g = rng.uniform(0.4, 1.9);
        acc += g;
        gaps.push(acc);
    }
    for &v in &gaps[..internal] {
        knots.push(v / acc);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    knots
}

fn so3_bits_eq(a: &SO3, b: &SO3) -> bool {
    let qa = a.quaternion();
    let qb = b.quaternion();
    qa.iter()
        .zip(qb.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn se3_bits_eq(a: &SE3, b: &SE3) -> bool {
    let ta = a.translation();
    let tb = b.translation();
    so3_bits_eq(&a.rotation(), &b.rotation())
        && ta
            .iter()
            .zip(tb.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn so3_objective(
    spline: &SO3Spline,
    params: &[f64],
    targets: &[SO3],
    weights: Option<&[f64]>,
    smoothness_weight: f64,
) -> f64 {
    let mut cost = 0.0;
    for (i, (&u, target)) in params.iter().zip(targets.iter()).enumerate() {
        let p = spline.eval(u).unwrap();
        let r = p.rminus(target);
        let w = weights.map_or(1.0, |ws| ws[i]);
        cost += 0.5 * w * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    }
    if smoothness_weight > 0.0 {
        for pair in spline.relative_twists().windows(2) {
            let d = [
                pair[1][0] - pair[0][0],
                pair[1][1] - pair[0][1],
                pair[1][2] - pair[0][2],
            ];
            cost += 0.5 * smoothness_weight * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
    }
    cost
}

fn se3_objective(
    spline: &SE3Spline,
    params: &[f64],
    targets: &[SE3],
    weights: Option<&[f64]>,
    smoothness_weight: f64,
) -> f64 {
    let mut cost = 0.0;
    for (i, (&u, target)) in params.iter().zip(targets.iter()).enumerate() {
        let p = spline.eval(u).unwrap();
        let r = p.rminus(target).unwrap();
        let w = weights.map_or(1.0, |ws| ws[i]);
        let r2: f64 = r.iter().map(|v| v * v).sum();
        cost += 0.5 * w * r2;
    }
    if smoothness_weight > 0.0 {
        for pair in spline.relative_twists().windows(2) {
            let mut d2 = 0.0;
            for k in 0..6 {
                let dk = pair[1][k] - pair[0][k];
                d2 += dk * dk;
            }
            cost += 0.5 * smoothness_weight * d2;
        }
    }
    cost
}

#[test]
fn so3_exact_recovery_clamped_open_nonuniform() {
    let mut rng = Rng64(0x5030_F170_0001);
    for &degree in &[2usize, 3, 4, 5] {
        let num_ctrl = degree + 5;
        let gt_ctrl = make_so3_chain(&mut rng, num_ctrl, 0.35);

        let clamped = SO3Spline::uniform_clamped(degree, gt_ctrl.clone()).unwrap();
        let opened = SO3Spline::uniform_open(degree, gt_ctrl.clone(), 0.4, -0.5).unwrap();
        let nu_knots = build_nonuniform_knots(degree, num_ctrl, &mut rng);
        let nonuniform = SO3Spline::new(degree, nu_knots, gt_ctrl.clone()).unwrap();

        for (label, gt) in [
            ("clamped", clamped),
            ("open", opened),
            ("nonuniform", nonuniform),
        ] {
            let (u0, u1) = gt.domain();
            let params = linspace(u0, u1, num_ctrl * 3);
            let mut targets = vec![SO3::identity(); params.len()];
            gt.eval_batch_into(&params, &mut targets).unwrap();

            let perturbed: Vec<SO3> = gt_ctrl
                .iter()
                .map(|p| p.rplus(&rng.vec3(0.18)).unwrap())
                .collect();

            let opts = if label == "open" || degree >= 4 {
                FitOptions {
                    grad_tol: 1e-13,
                    ..FitOptions::default()
                }
            } else {
                FitOptions::default()
            };

            let res = SO3Spline::fit_lsq(
                degree,
                gt.knots().to_vec(),
                &params,
                &targets,
                Some(&perturbed),
                None,
                opts,
            )
            .unwrap();

            assert!(
                res.converged,
                "SO3 {label} p={degree} did not converge: iters={} grad={}",
                res.iterations, res.grad_norm
            );
            assert!(
                res.final_cost <= 1e-22,
                "SO3 {label} p={degree} final_cost={} > 1e-22",
                res.final_cost
            );
            assert!(
                res.final_cost <= res.initial_cost,
                "SO3 {label} p={degree} cost increased"
            );

            let max_ctrl_err = res
                .spline
                .control_poses()
                .iter()
                .zip(gt_ctrl.iter())
                .map(|(a, b)| vec3_norm(&a.rminus(b)))
                .fold(0.0_f64, f64::max);
            assert!(
                max_ctrl_err <= 1e-11,
                "SO3 {label} p={degree} max_ctrl_err={max_ctrl_err:.3e} iters={} cost={:.3e} grad={:.3e} max_res={:.3e}",
                res.iterations,
                res.final_cost,
                res.grad_norm,
                res.max_residual_norm
            );

            let test_params = linspace(u0, u1, 61);
            let mut max_eval_err = 0.0_f64;
            for &u in &test_params {
                let p_fit = res.spline.eval(u).unwrap();
                let p_gt = gt.eval(u).unwrap();
                max_eval_err = max_eval_err.max(vec3_norm(&p_fit.rminus(&p_gt)));
            }
            assert!(
                max_eval_err <= 1e-11,
                "SO3 {label} p={degree} max_eval_err={max_eval_err}"
            );
        }
    }
}

#[test]
fn se3_exact_recovery_clamped_open_nonuniform() {
    let mut rng = Rng64(0x5E30_F170_0002);
    for &degree in &[2usize, 3, 4, 5] {
        let num_ctrl = degree + 5;
        let gt_ctrl = make_se3_chain(&mut rng, num_ctrl, 0.6, 0.3);

        let clamped = SE3Spline::uniform_clamped(degree, gt_ctrl.clone()).unwrap();
        let opened = SE3Spline::uniform_open(degree, gt_ctrl.clone(), 0.35, 1.2).unwrap();
        let nu_knots = build_nonuniform_knots(degree, num_ctrl, &mut rng);
        let nonuniform = SE3Spline::new(degree, nu_knots, gt_ctrl.clone()).unwrap();

        for (label, gt) in [
            ("clamped", clamped),
            ("open", opened),
            ("nonuniform", nonuniform),
        ] {
            let (u0, u1) = gt.domain();
            let params = linspace(u0, u1, num_ctrl * 3);
            let mut targets = vec![SE3::identity(); params.len()];
            gt.eval_batch_into(&params, &mut targets).unwrap();

            let perturbed: Vec<SE3> = gt_ctrl
                .iter()
                .map(|p| p.rplus(&rng.vec6(0.25, 0.16)).unwrap())
                .collect();

            let opts = if label == "open" || degree >= 4 {
                FitOptions {
                    grad_tol: 1e-13,
                    ..FitOptions::default()
                }
            } else {
                FitOptions::default()
            };

            let res = SE3Spline::fit_lsq(
                degree,
                gt.knots().to_vec(),
                &params,
                &targets,
                Some(&perturbed),
                None,
                opts,
            )
            .unwrap();

            assert!(
                res.converged,
                "SE3 {label} p={degree} did not converge: iters={} grad={}",
                res.iterations, res.grad_norm
            );
            assert!(
                res.final_cost <= 1e-22,
                "SE3 {label} p={degree} final_cost={} > 1e-22",
                res.final_cost
            );

            let max_ctrl_err = res
                .spline
                .control_poses()
                .iter()
                .zip(gt_ctrl.iter())
                .map(|(a, b)| vec6_norm(&a.rminus(b).unwrap()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_ctrl_err <= 1e-11,
                "SE3 {label} p={degree} max_ctrl_err={max_ctrl_err:.3e} iters={} cost={:.3e} grad={:.3e} max_res={:.3e}",
                res.iterations,
                res.final_cost,
                res.grad_norm,
                res.max_residual_norm
            );

            let test_params = linspace(u0, u1, 61);
            let mut max_eval_err = 0.0_f64;
            for &u in &test_params {
                let p_fit = res.spline.eval(u).unwrap();
                let p_gt = gt.eval(u).unwrap();
                max_eval_err = max_eval_err.max(vec6_norm(&p_fit.rminus(&p_gt).unwrap()));
            }
            assert!(
                max_eval_err <= 1e-11,
                "SE3 {label} p={degree} max_eval_err={max_eval_err}"
            );
        }
    }
}

#[test]
fn se3_pinned_c2_chunk_stitching() {
    let mut rng = Rng64(0xC257_17C4_0003);
    let degree = 3usize;
    let dt = 0.25_f64;
    let n1 = 8usize;
    let n2 = 9usize;
    let n3 = 8usize;

    let ctrl1 = make_se3_chain(&mut rng, n1, 0.5, 0.25);
    let chunk1 = SE3Spline::uniform_open(degree, ctrl1.clone(), dt, 0.0).unwrap();
    let t_j1 = chunk1.domain().1;

    let mut ctrl2_gt = Vec::with_capacity(n2);
    ctrl2_gt.extend_from_slice(&ctrl1[(n1 - degree)..n1]);
    let mut cur = *ctrl2_gt.last().unwrap();
    for _ in degree..n2 {
        cur = cur.rplus(&rng.vec6(0.45, 0.22)).unwrap();
        ctrl2_gt.push(cur);
    }
    let chunk2_gt = SE3Spline::uniform_open(degree, ctrl2_gt.clone(), dt, t_j1).unwrap();
    let t_j2 = chunk2_gt.domain().1;

    let mut ctrl3 = Vec::with_capacity(n3);
    ctrl3.extend_from_slice(&ctrl2_gt[(n2 - degree)..n2]);
    let mut cur3 = *ctrl3.last().unwrap();
    for _ in degree..n3 {
        cur3 = cur3.rplus(&rng.vec6(0.45, 0.22)).unwrap();
        ctrl3.push(cur3);
    }
    let chunk3 = SE3Spline::uniform_open(degree, ctrl3.clone(), dt, t_j2).unwrap();

    let params2 = linspace(t_j1, t_j2, 36);
    let mut targets2 = vec![SE3::identity(); params2.len()];
    chunk2_gt.eval_batch_into(&params2, &mut targets2).unwrap();
    let noisy_targets2: Vec<SE3> = targets2
        .iter()
        .map(|p| p.rplus(&rng.vec6(0.015, 0.01)).unwrap())
        .collect();

    let mut init_start = ctrl2_gt.clone();
    for pose in &mut init_start[degree..n2] {
        *pose = pose.rplus(&rng.vec6(0.25, 0.15)).unwrap();
    }
    let res_start = SE3Spline::fit_lsq(
        degree,
        chunk2_gt.knots().to_vec(),
        &params2,
        &noisy_targets2,
        Some(&init_start),
        None,
        FitOptions {
            pin_start: degree,
            rel_cost_tol: 0.0,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(res_start.converged);
    assert!(
        res_start.grad_norm <= 1e-10,
        "pin_start grad_norm={}",
        res_start.grad_norm
    );
    for (k, expected) in init_start.iter().enumerate().take(degree) {
        assert!(
            se3_bits_eq(&res_start.spline.control_poses()[k], expected),
            "pin_start pose {k} was mutated"
        );
    }
    let mut ws1 = chunk1.workspace().unwrap();
    let mut ws2 = res_start.spline.workspace().unwrap();
    let jet1 = chunk1
        .eval_jet_with_workspace(t_j1, 2, Side::Left, &mut ws1)
        .unwrap();
    let jet2 = res_start
        .spline
        .eval_jet_with_workspace(t_j1, 2, Side::Right, &mut ws2)
        .unwrap();
    assert!(vec6_norm(&jet1.pose.rminus(&jet2.pose).unwrap()) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet1.vel[i] - jet2.vel[i])) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet1.acc[i] - jet2.acc[i])) <= 1e-11);

    let mut init_end = ctrl2_gt.clone();
    for pose in &mut init_end[0..(n2 - degree)] {
        *pose = pose.rplus(&rng.vec6(0.25, 0.15)).unwrap();
    }
    let res_end = SE3Spline::fit_lsq(
        degree,
        chunk2_gt.knots().to_vec(),
        &params2,
        &noisy_targets2,
        Some(&init_end),
        None,
        FitOptions {
            pin_end: degree,
            rel_cost_tol: 0.0,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(res_end.converged);
    assert!(
        res_end.grad_norm <= 1e-10,
        "pin_end grad_norm={}",
        res_end.grad_norm
    );
    for (k, expected) in init_end.iter().enumerate().skip(n2 - degree) {
        assert!(
            se3_bits_eq(&res_end.spline.control_poses()[k], expected),
            "pin_end pose {k} was mutated"
        );
    }
    let mut ws2e = res_end.spline.workspace().unwrap();
    let mut ws3 = chunk3.workspace().unwrap();
    let jet2r = res_end
        .spline
        .eval_jet_with_workspace(t_j2, 2, Side::Left, &mut ws2e)
        .unwrap();
    let jet3l = chunk3
        .eval_jet_with_workspace(t_j2, 2, Side::Right, &mut ws3)
        .unwrap();
    assert!(vec6_norm(&jet2r.pose.rminus(&jet3l.pose).unwrap()) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet2r.vel[i] - jet3l.vel[i])) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet2r.acc[i] - jet3l.acc[i])) <= 1e-11);

    let mut init_both = ctrl2_gt.clone();
    for pose in &mut init_both[degree..(n2 - degree)] {
        *pose = pose.rplus(&rng.vec6(0.3, 0.18)).unwrap();
    }
    let res_both = SE3Spline::fit_lsq(
        degree,
        chunk2_gt.knots().to_vec(),
        &params2,
        &noisy_targets2,
        Some(&init_both),
        None,
        FitOptions {
            pin_start: degree,
            pin_end: degree,
            rel_cost_tol: 0.0,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(res_both.converged);
    assert!(
        res_both.grad_norm <= 1e-10,
        "pin_both grad_norm={}",
        res_both.grad_norm
    );
    for k in (0..degree).chain((n2 - degree)..n2) {
        assert!(
            se3_bits_eq(&res_both.spline.control_poses()[k], &init_both[k]),
            "pin_both pose {k} was mutated"
        );
    }
    let mut ws2b = res_both.spline.workspace().unwrap();
    let j2b_l = res_both
        .spline
        .eval_jet_with_workspace(t_j1, 2, Side::Right, &mut ws2b)
        .unwrap();
    let j2b_r = res_both
        .spline
        .eval_jet_with_workspace(t_j2, 2, Side::Left, &mut ws2b)
        .unwrap();
    assert!(vec6_norm(&jet1.pose.rminus(&j2b_l.pose).unwrap()) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet1.vel[i] - j2b_l.vel[i])) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| jet1.acc[i] - j2b_l.acc[i])) <= 1e-11);
    assert!(vec6_norm(&j2b_r.pose.rminus(&jet3l.pose).unwrap()) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| j2b_r.vel[i] - jet3l.vel[i])) <= 1e-11);
    assert!(vec6_norm(&std::array::from_fn(|i| j2b_r.acc[i] - jet3l.acc[i])) <= 1e-11);
}

#[test]
fn so3_pinned_c2_chunk_stitching() {
    let mut rng = Rng64(0x503C_2571_0004);
    let degree = 3usize;
    let dt = 0.2_f64;
    let n1 = 8usize;
    let n2 = 9usize;

    let ctrl1 = make_so3_chain(&mut rng, n1, 0.3);
    let chunk1 = SO3Spline::uniform_open(degree, ctrl1.clone(), dt, 0.0).unwrap();
    let t_j = chunk1.domain().1;

    let mut ctrl2 = Vec::with_capacity(n2);
    ctrl2.extend_from_slice(&ctrl1[(n1 - degree)..n1]);
    let mut cur = *ctrl2.last().unwrap();
    for _ in degree..n2 {
        cur = cur.rplus(&rng.vec3(0.28)).unwrap();
        ctrl2.push(cur);
    }
    let chunk2_gt = SO3Spline::uniform_open(degree, ctrl2.clone(), dt, t_j).unwrap();
    let (u0, u1) = chunk2_gt.domain();
    let params = linspace(u0, u1, 32);
    let mut targets = vec![SO3::identity(); params.len()];
    chunk2_gt.eval_batch_into(&params, &mut targets).unwrap();

    let mut init = ctrl2.clone();
    for pose in &mut init[degree..n2] {
        *pose = pose.rplus(&rng.vec3(0.2)).unwrap();
    }

    let res = SO3Spline::fit_lsq(
        degree,
        chunk2_gt.knots().to_vec(),
        &params,
        &targets,
        Some(&init),
        None,
        FitOptions {
            pin_start: degree,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(res.converged);
    assert!(res.grad_norm <= 1e-10);
    assert!(res.final_cost <= 1e-22);
    for (k, expected) in init.iter().enumerate().take(degree) {
        assert!(so3_bits_eq(&res.spline.control_poses()[k], expected));
    }

    let mut ws1 = chunk1.workspace().unwrap();
    let mut ws2 = res.spline.workspace().unwrap();
    let jet1 = chunk1
        .eval_jet_with_workspace(t_j, 2, Side::Left, &mut ws1)
        .unwrap();
    let jet2 = res
        .spline
        .eval_jet_with_workspace(t_j, 2, Side::Right, &mut ws2)
        .unwrap();
    assert!(vec3_norm(&jet1.pose.rminus(&jet2.pose)) <= 1e-11);
    assert!(vec3_norm(&std::array::from_fn(|i| jet1.vel[i] - jet2.vel[i])) <= 1e-11);
    assert!(vec3_norm(&std::array::from_fn(|i| jet1.acc[i] - jet2.acc[i])) <= 1e-11);
}

#[test]
fn noisy_overdetermined_kkt_and_smoothness_fd() {
    let mut rng = Rng64(0x4477_5007_0005);
    let degree = 3usize;
    let num_ctrl = 8usize;
    let h = 1e-6_f64;

    let so3_gt_ctrl = make_so3_chain(&mut rng, num_ctrl, 0.3);
    let so3_gt = SO3Spline::uniform_clamped(degree, so3_gt_ctrl.clone()).unwrap();
    let params = linspace(0.0, 1.0, 40);
    let mut so3_targets = vec![SO3::identity(); params.len()];
    so3_gt.eval_batch_into(&params, &mut so3_targets).unwrap();
    for p in &mut so3_targets {
        *p = p.rplus(&rng.vec3(0.025)).unwrap();
    }
    let weights: Vec<f64> = (0..params.len())
        .map(|i| 0.5 + 0.2 * ((i % 5) as f64))
        .collect();

    for &gamma in &[0.0_f64, 0.35] {
        let mut init = so3_gt_ctrl.clone();
        for p in &mut init[2..(num_ctrl - 1)] {
            *p = p.rplus(&rng.vec3(0.15)).unwrap();
        }
        let res = SO3Spline::fit_lsq(
            degree,
            so3_gt.knots().to_vec(),
            &params,
            &so3_targets,
            Some(&init),
            Some(&weights),
            FitOptions {
                pin_start: 2,
                pin_end: 1,
                smoothness_weight: gamma,
                rel_cost_tol: 0.0,
                max_iters: 100,
                ..FitOptions::default()
            },
        )
        .unwrap();
        assert!(res.converged, "SO3 noisy gamma={gamma} did not converge");
        assert!(
            res.grad_norm <= 1e-10,
            "SO3 noisy gamma={gamma} grad_norm={}",
            res.grad_norm
        );

        let opt_ctrl = res.spline.control_poses().to_vec();
        let mut max_fd_grad = 0.0_f64;
        for k in 2..(num_ctrl - 1) {
            for d in 0..3 {
                let mut e = [0.0; 3];
                e[d] = h;
                let mut plus = opt_ctrl.clone();
                plus[k] = opt_ctrl[k].rplus(&e).unwrap();
                e[d] = -h;
                let mut minus = opt_ctrl.clone();
                minus[k] = opt_ctrl[k].rplus(&e).unwrap();
                let sp_p = SO3Spline::new(degree, so3_gt.knots().to_vec(), plus).unwrap();
                let sp_m = SO3Spline::new(degree, so3_gt.knots().to_vec(), minus).unwrap();
                let fd = (so3_objective(&sp_p, &params, &so3_targets, Some(&weights), gamma)
                    - so3_objective(&sp_m, &params, &so3_targets, Some(&weights), gamma))
                    / (2.0 * h);
                max_fd_grad = max_fd_grad.max(fd.abs());
            }
        }
        assert!(
            max_fd_grad <= 1e-8,
            "SO3 noisy gamma={gamma} max_fd_grad={max_fd_grad}"
        );
    }

    let se3_gt_ctrl = make_se3_chain(&mut rng, num_ctrl, 0.5, 0.25);
    let se3_gt = SE3Spline::uniform_clamped(degree, se3_gt_ctrl.clone()).unwrap();
    let mut se3_targets = vec![SE3::identity(); params.len()];
    se3_gt.eval_batch_into(&params, &mut se3_targets).unwrap();
    for p in &mut se3_targets {
        *p = p.rplus(&rng.vec6(0.03, 0.02)).unwrap();
    }

    for &gamma in &[0.0_f64, 0.25] {
        let mut init = se3_gt_ctrl.clone();
        for p in &mut init[1..(num_ctrl - 2)] {
            *p = p.rplus(&rng.vec6(0.2, 0.12)).unwrap();
        }
        let res = SE3Spline::fit_lsq(
            degree,
            se3_gt.knots().to_vec(),
            &params,
            &se3_targets,
            Some(&init),
            Some(&weights),
            FitOptions {
                pin_start: 1,
                pin_end: 2,
                smoothness_weight: gamma,
                rel_cost_tol: 0.0,
                max_iters: 100,
                ..FitOptions::default()
            },
        )
        .unwrap();
        assert!(res.converged, "SE3 noisy gamma={gamma} did not converge");
        assert!(
            res.grad_norm <= 1e-10,
            "SE3 noisy gamma={gamma} grad_norm={}",
            res.grad_norm
        );

        let opt_ctrl = res.spline.control_poses().to_vec();
        let mut max_fd_grad = 0.0_f64;
        for k in 1..(num_ctrl - 2) {
            for d in 0..6 {
                let mut e = [0.0; 6];
                e[d] = h;
                let mut plus = opt_ctrl.clone();
                plus[k] = opt_ctrl[k].rplus(&e).unwrap();
                e[d] = -h;
                let mut minus = opt_ctrl.clone();
                minus[k] = opt_ctrl[k].rplus(&e).unwrap();
                let sp_p = SE3Spline::new(degree, se3_gt.knots().to_vec(), plus).unwrap();
                let sp_m = SE3Spline::new(degree, se3_gt.knots().to_vec(), minus).unwrap();
                let fd = (se3_objective(&sp_p, &params, &se3_targets, Some(&weights), gamma)
                    - se3_objective(&sp_m, &params, &se3_targets, Some(&weights), gamma))
                    / (2.0 * h);
                max_fd_grad = max_fd_grad.max(fd.abs());
            }
        }
        assert!(
            max_fd_grad <= 1e-8,
            "SE3 noisy gamma={gamma} max_fd_grad={max_fd_grad}"
        );
    }

    let mut weighted_targets = Vec::new();
    let mut sample_w = Vec::new();
    for (i, &u) in params.iter().enumerate() {
        let p = se3_gt.eval(u).unwrap();
        if i == 10 {
            weighted_targets.push(p.rplus(&[5.0, -4.0, 3.0, 1.0, -0.8, 0.7]).unwrap());
            sample_w.push(0.0);
        } else {
            weighted_targets.push(p);
            sample_w.push(2.5);
        }
    }
    let res_w = SE3Spline::fit_lsq(
        degree,
        se3_gt.knots().to_vec(),
        &params,
        &weighted_targets,
        None,
        Some(&sample_w),
        FitOptions::default(),
    )
    .unwrap();
    assert!(res_w.converged);
    assert!(res_w.final_cost <= 1e-22);
    assert!(res_w.max_residual_norm > 1.0);
}

#[test]
fn default_initialization_unsorted_and_open_knots() {
    let mut rng = Rng64(0xDEFA_0170_0006);
    let degree = 3usize;
    let num_ctrl = 8usize;
    let gt_ctrl = make_se3_chain(&mut rng, num_ctrl, 0.4, 0.25);

    for gt in [
        SE3Spline::uniform_clamped(degree, gt_ctrl.clone()).unwrap(),
        SE3Spline::uniform_open(degree, gt_ctrl.clone(), 0.3, -1.0).unwrap(),
    ] {
        let (u0, u1) = gt.domain();
        let mut params = linspace(u0, u1, 24);
        params.push(params[5]);
        params.reverse();
        let mut targets = vec![SE3::identity(); params.len()];
        gt.eval_batch_into(&params, &mut targets).unwrap();

        let res = SE3Spline::fit_lsq(
            degree,
            gt.knots().to_vec(),
            &params,
            &targets,
            None,
            None,
            FitOptions::default(),
        )
        .unwrap();
        assert!(res.converged);
        assert!(res.final_cost <= 1e-22);
        let max_err = res
            .spline
            .control_poses()
            .iter()
            .zip(gt_ctrl.iter())
            .map(|(a, b)| vec6_norm(&a.rminus(b).unwrap()))
            .fold(0.0_f64, f64::max);
        assert!(max_err <= 1e-11, "default init max_err={max_err}");
    }
}

#[test]
fn fit_adversarial_and_error_cases() {
    let mut rng = Rng64(0xAD7E_5A21_0007);
    let degree = 3usize;
    let num_ctrl = 7usize;
    let ctrl = make_so3_chain(&mut rng, num_ctrl, 0.2);
    let sp = SO3Spline::uniform_clamped(degree, ctrl.clone()).unwrap();
    let knots = sp.knots().to_vec();
    let params = linspace(0.0, 1.0, 16);
    let mut targets = vec![SO3::identity(); params.len()];
    sp.eval_batch_into(&params, &mut targets).unwrap();

    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            Some(&ctrl),
            None,
            FitOptions {
                pin_start: 4,
                pin_end: 3,
                ..FitOptions::default()
            }
        ),
        Err(LieError::InvalidDomain)
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            Some(&ctrl),
            None,
            FitOptions {
                pin_start: 5,
                pin_end: 4,
                ..FitOptions::default()
            }
        ),
        Err(LieError::InvalidDomain)
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            None,
            None,
            FitOptions {
                pin_start: 2,
                ..FitOptions::default()
            }
        ),
        Err(LieError::InvalidDomain)
    ));

    let mut bad_w = vec![1.0; params.len()];
    bad_w[3] = -0.1;
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            None,
            Some(&bad_w),
            FitOptions::default()
        ),
        Err(LieError::InvalidDomain)
    ));
    bad_w[3] = f64::NAN;
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            None,
            Some(&bad_w),
            FitOptions::default()
        ),
        Err(LieError::NonFiniteInput)
    ));

    let mut bad_params = params.clone();
    bad_params[2] = 1.5;
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &bad_params,
            &targets,
            None,
            None,
            FitOptions::default()
        ),
        Err(LieError::ParameterOutOfRange { .. })
    ));

    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &[],
            &[],
            None,
            None,
            FitOptions::default()
        ),
        Err(LieError::InvalidDomain)
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets[..5],
            None,
            None,
            FitOptions::default()
        ),
        Err(LieError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            Some(&ctrl[..5]),
            None,
            FitOptions::default()
        ),
        Err(LieError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            0,
            knots.clone(),
            &params,
            &targets,
            None,
            None,
            FitOptions::default()
        ),
        Err(LieError::InvalidDegree { degree: 0 })
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            None,
            None,
            FitOptions {
                smoothness_weight: -1.0,
                ..FitOptions::default()
            }
        ),
        Err(LieError::InvalidDomain)
    ));
    assert!(matches!(
        SO3Spline::fit_lsq(
            degree,
            knots.clone(),
            &params,
            &targets,
            None,
            None,
            FitOptions {
                initial_damping: f64::INFINITY,
                ..FitOptions::default()
            }
        ),
        Err(LieError::NonFiniteInput)
    ));

    let exact_res = SO3Spline::fit_lsq(
        degree,
        knots.clone(),
        &params,
        &targets,
        Some(&ctrl),
        None,
        FitOptions::default(),
    )
    .unwrap();
    assert_eq!(exact_res.iterations, 0);
    assert!(exact_res.converged);
    assert!(exact_res.final_cost <= 1e-28);

    let near_pi_ctrl: Vec<SO3> = (0..num_ctrl)
        .map(|i| {
            let angle = (PI - 1e-4) * (i as f64 / (num_ctrl - 1) as f64);
            SO3::exp(&[0.0, 0.0, angle]).unwrap()
        })
        .collect();
    let near_pi_sp = SO3Spline::uniform_clamped(degree, near_pi_ctrl.clone()).unwrap();
    let near_pi_params = linspace(0.0, 1.0, 24);
    let mut near_pi_targets = vec![SO3::identity(); near_pi_params.len()];
    near_pi_sp
        .eval_batch_into(&near_pi_params, &mut near_pi_targets)
        .unwrap();
    let near_pi_init: Vec<SO3> = near_pi_ctrl
        .iter()
        .map(|p| p.rplus(&[0.03, -0.02, 0.04]).unwrap())
        .collect();
    let res_pi = SO3Spline::fit_lsq(
        degree,
        near_pi_sp.knots().to_vec(),
        &near_pi_params,
        &near_pi_targets,
        Some(&near_pi_init),
        None,
        FitOptions::default(),
    )
    .unwrap();
    assert!(res_pi.converged);
    assert!(res_pi.final_cost <= 1e-22);

    let under_params = [0.0, 0.5, 1.0];
    let under_targets = [
        SE3::identity(),
        SE3::exp(&[0.5, -0.2, 0.3, 0.1, 0.2, -0.1]).unwrap(),
        SE3::exp(&[1.0, -0.3, 0.6, 0.2, 0.3, -0.2]).unwrap(),
    ];
    let under_knots = SE3Spline::uniform_clamped(3, vec![SE3::identity(); 8])
        .unwrap()
        .knots()
        .to_vec();
    let res_under = SE3Spline::fit_lsq(
        3,
        under_knots,
        &under_params,
        &under_targets,
        None,
        None,
        FitOptions {
            initial_damping: 0.0,
            smoothness_weight: 0.1,
            rel_cost_tol: 0.0,
            max_iters: 100,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(res_under.converged);
    assert!(res_under.grad_norm <= 1e-10);
    assert!(res_under.final_cost.is_finite());
}

#[test]
fn convergence_flags_on_damping_stall_and_exact_one_step() {
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    let params = [0.0, 1.0];

    let so3_init = [SO3::identity(), SO3::identity()];
    let so3_targets = [SO3::exp(&[0.5, 0.0, 0.0]).unwrap(), SO3::identity()];

    let so3_stall = SO3Spline::fit_lsq(
        1,
        knots.clone(),
        &params,
        &so3_targets,
        Some(&so3_init),
        None,
        FitOptions {
            initial_damping: 1e12,
            rel_cost_tol: 0.0,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(!so3_stall.converged);
    assert!(so3_stall.grad_norm > 0.4);
    assert!((so3_stall.final_cost - 0.125).abs() < 1e-12);

    let so3_one_step = SO3Spline::fit_lsq(
        1,
        knots.clone(),
        &params,
        &so3_targets,
        Some(&so3_init),
        None,
        FitOptions {
            initial_damping: 0.0,
            max_iters: 1,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(so3_one_step.converged);
    assert_eq!(so3_one_step.iterations, 1);
    assert!(so3_one_step.final_cost <= 1e-28);
    assert!(so3_one_step.grad_norm <= 1e-14);

    let se3_init = [SE3::identity(), SE3::identity()];
    let se3_targets = [
        SE3::exp(&[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        SE3::identity(),
    ];

    let se3_stall = SE3Spline::fit_lsq(
        1,
        knots.clone(),
        &params,
        &se3_targets,
        Some(&se3_init),
        None,
        FitOptions {
            initial_damping: 1e12,
            rel_cost_tol: 0.0,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(!se3_stall.converged);
    assert!(se3_stall.grad_norm > 0.4);
    assert!((se3_stall.final_cost - 0.125).abs() < 1e-12);

    let se3_one_step = SE3Spline::fit_lsq(
        1,
        knots,
        &params,
        &se3_targets,
        Some(&se3_init),
        None,
        FitOptions {
            initial_damping: 0.0,
            max_iters: 1,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(se3_one_step.converged);
    assert_eq!(se3_one_step.iterations, 1);
    assert!(se3_one_step.final_cost <= 1e-28);
    assert!(se3_one_step.grad_norm <= 1e-14);
}
