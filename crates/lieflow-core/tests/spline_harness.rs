use std::f64::consts::PI;

#[cfg(feature = "parallel")]
use lieflow_core::{SE3Jet, SO3Jet};
use lieflow_core::{SE3Spline, SO3Spline, SE3, SO3};

const OPTIMAL_STEP: f64 = 6.055_454_452_393_343e-6;
const COARSE_STEP: f64 = 1.0e-3;
const MID_STEP: f64 = 1.0e-4;
const MIN_CONVERGENCE_CHECKS: usize = 10;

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
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }

    fn unit3(&mut self) -> [f64; 3] {
        loop {
            let v = [
                self.uniform(-1.0, 1.0),
                self.uniform(-1.0, 1.0),
                self.uniform(-1.0, 1.0),
            ];
            let n = vec_norm(&v);
            if n > 1e-6 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }

    fn vec3(&mut self, bound: f64) -> [f64; 3] {
        [
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
        ]
    }
}

fn vec_norm<const N: usize>(v: &[f64; N]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn vec_diff_norm<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

fn make_so3_poses(rng: &mut Rng64, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SO3> {
    let mut poses = Vec::with_capacity(count);
    let mut cur = SO3::exp(&rng.vec3(0.8)).unwrap();
    poses.push(cur);
    for _ in 1..count {
        let axis = rng.unit3();
        let angle = rng.uniform(angle_lo, angle_hi);
        let step = SO3::exp(&[axis[0] * angle, axis[1] * angle, axis[2] * angle]).unwrap();
        cur = cur.compose(&step);
        poses.push(cur);
    }
    poses
}

fn make_se3_poses(rng: &mut Rng64, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SE3> {
    let rots = make_so3_poses(rng, count, angle_lo, angle_hi);
    let mut poses = Vec::with_capacity(count);
    let mut pos = rng.vec3(1.0);
    for r in rots {
        poses.push(SE3::from_rot_trans(r, pos).unwrap());
        let step = rng.vec3(1.2);
        pos = [pos[0] + step[0], pos[1] + step[1], pos[2] + step[2]];
    }
    poses
}

fn make_nonuniform_knots(degree: usize, num_ctrlpts: usize) -> Vec<f64> {
    let num_interior = num_ctrlpts - degree - 1;
    let mut knots = vec![0.0; degree + 1];
    let mut cur = 0.0;
    for k in 0..num_interior {
        let inc = if k % 3 == 1 && degree >= 2 {
            0.0
        } else {
            0.17 + 0.09 * ((k % 4) as f64)
        };
        cur += inc;
        if cur == 0.0 {
            cur = 0.21;
        }
        knots.push(cur);
    }
    let end = cur + 0.31;
    knots.extend(std::iter::repeat_n(end, degree + 1));
    knots
}

fn interior_sample_points(knots: &[f64], degree: usize, num_ctrlpts: usize) -> Vec<f64> {
    let mut pts = Vec::new();
    for s in degree..num_ctrlpts {
        let a = knots[s];
        let b = knots[s + 1];
        if b - a > 1e-2 {
            pts.push(a + 0.37 * (b - a));
            pts.push(a + 0.68 * (b - a));
        }
    }
    pts
}

#[derive(Clone, Copy)]
struct SpanSample {
    u: f64,
    lo: f64,
    hi: f64,
    degree: usize,
}

fn check_fd_and_order<const N: usize, F>(
    label: &str,
    analytic: &[f64; N],
    f_scale: f64,
    sample: SpanSample,
    fd_at: F,
    conv_count: &mut usize,
) where
    F: Fn(f64) -> [f64; N],
{
    let char_len = (sample.hi - sample.lo) / (sample.degree as f64).sqrt();
    let h_opt = OPTIMAL_STEP * char_len;
    let h_coarse = COARSE_STEP * char_len;
    let h_mid = MID_STEP * char_len;

    let scale = 1.0 + vec_norm(analytic) + f_scale;
    let fd_opt = fd_at(h_opt);
    let err_opt = vec_diff_norm(analytic, &fd_opt);
    assert!(
        err_opt <= 1e-9 * scale,
        "{label}: err at h* = {err_opt:e} exceeds 1e-9*scale (scale={scale:e}, u={})",
        sample.u
    );

    if sample.u - sample.lo > 2.0 * h_coarse && sample.hi - sample.u > 2.0 * h_coarse {
        let e_coarse = vec_diff_norm(analytic, &fd_at(h_coarse));
        let e_mid = vec_diff_norm(analytic, &fd_at(h_mid));
        if e_mid > 1e-10 * scale {
            let ratio = e_coarse / e_mid;
            assert!(
                (50.0..=200.0).contains(&ratio),
                "{label}: O(h^2) ratio = {ratio} (e_coarse={e_coarse:e}, e_mid={e_mid:e})"
            );
            *conv_count += 1;
        }
    }
}

#[derive(Default)]
struct ConvCounts {
    body_d1: usize,
    body_d2: usize,
    body_d3: usize,
    spatial_d1: usize,
    spatial_d2: usize,
    spatial_d3: usize,
}

fn verify_so3_spline(tag: &str, sp: &SO3Spline, counts: &mut ConvCounts) {
    let knots = sp.knots();
    let p = sp.degree();
    let samples = interior_sample_points(knots, p, sp.num_control_poses());
    for u in samples {
        let mut span_lo = sp.domain().0;
        let mut span_hi = sp.domain().1;
        for s in p..sp.num_control_poses() {
            if u >= knots[s] && u < knots[s + 1] {
                span_lo = knots[s];
                span_hi = knots[s + 1];
                break;
            }
        }
        let sample = SpanSample {
            u,
            lo: span_lo,
            hi: span_hi,
            degree: p,
        };
        let jet = sp.eval_jet(u, 3).unwrap();

        check_fd_and_order(
            &format!("{tag} SO3 body vel"),
            &jet.vel,
            0.0,
            sample,
            |h| {
                let rp = sp.eval(u + h).unwrap();
                let rm = sp.eval(u - h).unwrap();
                let dp = rp.rminus(&jet.pose);
                let dm = rm.rminus(&jet.pose);
                [
                    (dp[0] - dm[0]) / (2.0 * h),
                    (dp[1] - dm[1]) / (2.0 * h),
                    (dp[2] - dm[2]) / (2.0 * h),
                ]
            },
            &mut counts.body_d1,
        );

        check_fd_and_order(
            &format!("{tag} SO3 body acc"),
            &jet.acc,
            vec_norm(&jet.vel),
            sample,
            |h| {
                let vp = sp.eval_jet(u + h, 1).unwrap().vel;
                let vm = sp.eval_jet(u - h, 1).unwrap().vel;
                [
                    (vp[0] - vm[0]) / (2.0 * h),
                    (vp[1] - vm[1]) / (2.0 * h),
                    (vp[2] - vm[2]) / (2.0 * h),
                ]
            },
            &mut counts.body_d2,
        );

        check_fd_and_order(
            &format!("{tag} SO3 body jerk"),
            &jet.jerk,
            vec_norm(&jet.acc),
            sample,
            |h| {
                let ap = sp.eval_jet(u + h, 2).unwrap().acc;
                let am = sp.eval_jet(u - h, 2).unwrap().acc;
                [
                    (ap[0] - am[0]) / (2.0 * h),
                    (ap[1] - am[1]) / (2.0 * h),
                    (ap[2] - am[2]) / (2.0 * h),
                ]
            },
            &mut counts.body_d3,
        );

        let sv = jet.spatial_vel();
        let sa = jet.spatial_acc();
        let sj = jet.spatial_jerk();
        check_fd_and_order(
            &format!("{tag} SO3 spatial vel"),
            &sv,
            0.0,
            sample,
            |h| {
                let rp = sp.eval(u + h).unwrap();
                let rm = sp.eval(u - h).unwrap();
                let dp = rp.lminus(&jet.pose);
                let dm = rm.lminus(&jet.pose);
                [
                    (dp[0] - dm[0]) / (2.0 * h),
                    (dp[1] - dm[1]) / (2.0 * h),
                    (dp[2] - dm[2]) / (2.0 * h),
                ]
            },
            &mut counts.spatial_d1,
        );
        check_fd_and_order(
            &format!("{tag} SO3 spatial acc"),
            &sa,
            vec_norm(&sv),
            sample,
            |h| {
                let vp = sp.eval_jet(u + h, 1).unwrap().spatial_vel();
                let vm = sp.eval_jet(u - h, 1).unwrap().spatial_vel();
                [
                    (vp[0] - vm[0]) / (2.0 * h),
                    (vp[1] - vm[1]) / (2.0 * h),
                    (vp[2] - vm[2]) / (2.0 * h),
                ]
            },
            &mut counts.spatial_d2,
        );
        check_fd_and_order(
            &format!("{tag} SO3 spatial jerk"),
            &sj,
            vec_norm(&sa),
            sample,
            |h| {
                let ap = sp.eval_jet(u + h, 2).unwrap().spatial_acc();
                let am = sp.eval_jet(u - h, 2).unwrap().spatial_acc();
                [
                    (ap[0] - am[0]) / (2.0 * h),
                    (ap[1] - am[1]) / (2.0 * h),
                    (ap[2] - am[2]) / (2.0 * h),
                ]
            },
            &mut counts.spatial_d3,
        );
    }
}

fn verify_se3_spline(tag: &str, sp: &SE3Spline, counts: &mut ConvCounts) {
    let knots = sp.knots();
    let p = sp.degree();
    let samples = interior_sample_points(knots, p, sp.num_control_poses());
    for u in samples {
        let mut span_lo = sp.domain().0;
        let mut span_hi = sp.domain().1;
        for s in p..sp.num_control_poses() {
            if u >= knots[s] && u < knots[s + 1] {
                span_lo = knots[s];
                span_hi = knots[s + 1];
                break;
            }
        }
        let sample = SpanSample {
            u,
            lo: span_lo,
            hi: span_hi,
            degree: p,
        };
        let jet = sp.eval_jet(u, 3).unwrap();

        check_fd_and_order(
            &format!("{tag} SE3 body vel"),
            &jet.vel,
            0.0,
            sample,
            |h| {
                let tp = sp.eval(u + h).unwrap();
                let tm = sp.eval(u - h).unwrap();
                let dp = tp.rminus(&jet.pose).unwrap();
                let dm = tm.rminus(&jet.pose).unwrap();
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (dp[k] - dm[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.body_d1,
        );

        check_fd_and_order(
            &format!("{tag} SE3 body acc"),
            &jet.acc,
            vec_norm(&jet.vel),
            sample,
            |h| {
                let vp = sp.eval_jet(u + h, 1).unwrap().vel;
                let vm = sp.eval_jet(u - h, 1).unwrap().vel;
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (vp[k] - vm[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.body_d2,
        );

        check_fd_and_order(
            &format!("{tag} SE3 body jerk"),
            &jet.jerk,
            vec_norm(&jet.acc),
            sample,
            |h| {
                let ap = sp.eval_jet(u + h, 2).unwrap().acc;
                let am = sp.eval_jet(u - h, 2).unwrap().acc;
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (ap[k] - am[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.body_d3,
        );

        let sv = jet.spatial_vel();
        let sa = jet.spatial_acc();
        let sj = jet.spatial_jerk();
        check_fd_and_order(
            &format!("{tag} SE3 spatial vel"),
            &sv,
            0.0,
            sample,
            |h| {
                let tp = sp.eval(u + h).unwrap();
                let tm = sp.eval(u - h).unwrap();
                let dp = tp.lminus(&jet.pose).unwrap();
                let dm = tm.lminus(&jet.pose).unwrap();
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (dp[k] - dm[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.spatial_d1,
        );
        check_fd_and_order(
            &format!("{tag} SE3 spatial acc"),
            &sa,
            vec_norm(&sv),
            sample,
            |h| {
                let vp = sp.eval_jet(u + h, 1).unwrap().spatial_vel();
                let vm = sp.eval_jet(u - h, 1).unwrap().spatial_vel();
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (vp[k] - vm[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.spatial_d2,
        );
        check_fd_and_order(
            &format!("{tag} SE3 spatial jerk"),
            &sj,
            vec_norm(&sa),
            sample,
            |h| {
                let ap = sp.eval_jet(u + h, 2).unwrap().spatial_acc();
                let am = sp.eval_jet(u - h, 2).unwrap().spatial_acc();
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = (ap[k] - am[k]) / (2.0 * h);
                }
                out
            },
            &mut counts.spatial_d3,
        );
    }
}

#[test]
fn so3_spline_derivatives_fd_and_o_h2_convergence() {
    let mut rng = Rng64(0x5035_011E);
    let mut counts = ConvCounts::default();

    for p in 1..=5 {
        let count = p + 5;

        let poses_clamped = make_so3_poses(&mut rng, count, 0.35, 1.4);
        let sp_clamped = SO3Spline::uniform_clamped(p, poses_clamped).unwrap();
        verify_so3_spline(&format!("clamped p={p}"), &sp_clamped, &mut counts);

        let poses_open = make_so3_poses(&mut rng, count, 0.35, 1.4);
        let sp_open = SO3Spline::uniform_open(p, poses_open, 0.4, -0.7).unwrap();
        verify_so3_spline(&format!("open p={p}"), &sp_open, &mut counts);

        let poses_nu = make_so3_poses(&mut rng, count, 0.35, 1.4);
        let knots_nu = make_nonuniform_knots(p, count);
        let sp_nu = SO3Spline::new(p, knots_nu, poses_nu).unwrap();
        verify_so3_spline(&format!("nonuniform p={p}"), &sp_nu, &mut counts);

        let poses_small = make_so3_poses(&mut rng, count, 1e-6, 1e-4);
        let sp_small = SO3Spline::uniform_clamped(p, poses_small).unwrap();
        verify_so3_spline(&format!("small-angle p={p}"), &sp_small, &mut counts);

        let poses_pi = make_so3_poses(&mut rng, count, PI - 0.15, PI - 0.02);
        let sp_pi = SO3Spline::uniform_clamped(p, poses_pi).unwrap();
        verify_so3_spline(&format!("near-pi p={p}"), &sp_pi, &mut counts);
    }

    assert!(
        counts.body_d1 >= MIN_CONVERGENCE_CHECKS,
        "SO3 body d1 O(h^2) count too low: {}",
        counts.body_d1
    );
    assert!(
        counts.body_d2 >= MIN_CONVERGENCE_CHECKS,
        "SO3 body d2 O(h^2) count too low: {}",
        counts.body_d2
    );
    assert!(
        counts.body_d3 >= MIN_CONVERGENCE_CHECKS,
        "SO3 body d3 O(h^2) count too low: {}",
        counts.body_d3
    );
    assert!(
        counts.spatial_d1 >= MIN_CONVERGENCE_CHECKS,
        "SO3 spatial d1 O(h^2) count too low: {}",
        counts.spatial_d1
    );
    assert!(
        counts.spatial_d2 >= MIN_CONVERGENCE_CHECKS,
        "SO3 spatial d2 O(h^2) count too low: {}",
        counts.spatial_d2
    );
    assert!(
        counts.spatial_d3 >= MIN_CONVERGENCE_CHECKS,
        "SO3 spatial d3 O(h^2) count too low: {}",
        counts.spatial_d3
    );
    println!(
        "SO3 spline O(h^2) verified counts: body=({}, {}, {}), spatial=({}, {}, {})",
        counts.body_d1,
        counts.body_d2,
        counts.body_d3,
        counts.spatial_d1,
        counts.spatial_d2,
        counts.spatial_d3
    );
}

#[test]
fn se3_spline_derivatives_fd_and_o_h2_convergence() {
    let mut rng = Rng64(0x5E35_022F);
    let mut counts = ConvCounts::default();

    for p in 1..=5 {
        let count = p + 5;

        let poses_clamped = make_se3_poses(&mut rng, count, 0.35, 1.4);
        let sp_clamped = SE3Spline::uniform_clamped(p, poses_clamped).unwrap();
        verify_se3_spline(&format!("clamped p={p}"), &sp_clamped, &mut counts);

        let poses_open = make_se3_poses(&mut rng, count, 0.35, 1.4);
        let sp_open = SE3Spline::uniform_open(p, poses_open, 0.35, 2.0).unwrap();
        verify_se3_spline(&format!("open p={p}"), &sp_open, &mut counts);

        let poses_nu = make_se3_poses(&mut rng, count, 0.35, 1.4);
        let knots_nu = make_nonuniform_knots(p, count);
        let sp_nu = SE3Spline::new(p, knots_nu, poses_nu).unwrap();
        verify_se3_spline(&format!("nonuniform p={p}"), &sp_nu, &mut counts);

        let poses_small = make_se3_poses(&mut rng, count, 1e-6, 1e-4);
        let sp_small = SE3Spline::uniform_clamped(p, poses_small).unwrap();
        verify_se3_spline(&format!("small-angle p={p}"), &sp_small, &mut counts);

        let poses_pi = make_se3_poses(&mut rng, count, PI - 0.15, PI - 0.02);
        let sp_pi = SE3Spline::uniform_clamped(p, poses_pi).unwrap();
        verify_se3_spline(&format!("near-pi p={p}"), &sp_pi, &mut counts);
    }

    assert!(
        counts.body_d1 >= MIN_CONVERGENCE_CHECKS,
        "SE3 body d1 O(h^2) count too low: {}",
        counts.body_d1
    );
    assert!(
        counts.body_d2 >= MIN_CONVERGENCE_CHECKS,
        "SE3 body d2 O(h^2) count too low: {}",
        counts.body_d2
    );
    assert!(
        counts.body_d3 >= MIN_CONVERGENCE_CHECKS,
        "SE3 body d3 O(h^2) count too low: {}",
        counts.body_d3
    );
    assert!(
        counts.spatial_d1 >= MIN_CONVERGENCE_CHECKS,
        "SE3 spatial d1 O(h^2) count too low: {}",
        counts.spatial_d1
    );
    assert!(
        counts.spatial_d2 >= MIN_CONVERGENCE_CHECKS,
        "SE3 spatial d2 O(h^2) count too low: {}",
        counts.spatial_d2
    );
    assert!(
        counts.spatial_d3 >= MIN_CONVERGENCE_CHECKS,
        "SE3 spatial d3 O(h^2) count too low: {}",
        counts.spatial_d3
    );
    println!(
        "SE3 spline O(h^2) verified counts: body=({}, {}, {}), spatial=({}, {}, {})",
        counts.body_d1,
        counts.body_d2,
        counts.body_d3,
        counts.spatial_d1,
        counts.spatial_d2,
        counts.spatial_d3
    );
}

#[test]
fn high_degree_above_stack_limit_central_fd_verification() {
    let mut rng = Rng64(0x1818_CAFE);
    let p = 18;
    let count = p + 3;

    let r_poses = make_so3_poses(&mut rng, count, 0.35, 0.95);
    let so3_sp = SO3Spline::uniform_clamped(p, r_poses).unwrap();
    let mut so3_counts = ConvCounts::default();
    verify_so3_spline("high-deg p=18", &so3_sp, &mut so3_counts);
    assert!(
        so3_counts.body_d1 >= 4,
        "p=18 SO3 body_d1={}",
        so3_counts.body_d1
    );
    assert!(
        so3_counts.body_d2 >= 4,
        "p=18 SO3 body_d2={}",
        so3_counts.body_d2
    );
    assert!(
        so3_counts.body_d3 >= 4,
        "p=18 SO3 body_d3={}",
        so3_counts.body_d3
    );
    assert!(
        so3_counts.spatial_d1 >= 4,
        "p=18 SO3 spatial_d1={}",
        so3_counts.spatial_d1
    );
    assert!(
        so3_counts.spatial_d2 >= 4,
        "p=18 SO3 spatial_d2={}",
        so3_counts.spatial_d2
    );
    assert!(
        so3_counts.spatial_d3 >= 4,
        "p=18 SO3 spatial_d3={}",
        so3_counts.spatial_d3
    );

    let t_poses = make_se3_poses(&mut rng, count, 0.35, 0.95);
    let se3_sp = SE3Spline::uniform_clamped(p, t_poses).unwrap();
    let mut se3_counts = ConvCounts::default();
    verify_se3_spline("high-deg p=18", &se3_sp, &mut se3_counts);
    assert!(
        se3_counts.body_d1 >= 4,
        "p=18 SE3 body_d1={}",
        se3_counts.body_d1
    );
    assert!(
        se3_counts.body_d2 >= 4,
        "p=18 SE3 body_d2={}",
        se3_counts.body_d2
    );
    assert!(
        se3_counts.body_d3 >= 4,
        "p=18 SE3 body_d3={}",
        se3_counts.body_d3
    );
    assert!(
        se3_counts.spatial_d1 >= 4,
        "p=18 SE3 spatial_d1={}",
        se3_counts.spatial_d1
    );
    assert!(
        se3_counts.spatial_d2 >= 4,
        "p=18 SE3 spatial_d2={}",
        se3_counts.spatial_d2
    );
    assert!(
        se3_counts.spatial_d3 >= 4,
        "p=18 SE3 spatial_d3={}",
        se3_counts.spatial_d3
    );
    println!(
        "High-degree p=18 O(h^2) verified counts: SO3 body=({}, {}, {}) spatial=({}, {}, {}); SE3 body=({}, {}, {}) spatial=({}, {}, {})",
        so3_counts.body_d1,
        so3_counts.body_d2,
        so3_counts.body_d3,
        so3_counts.spatial_d1,
        so3_counts.spatial_d2,
        so3_counts.spatial_d3,
        se3_counts.body_d1,
        se3_counts.body_d2,
        se3_counts.body_d3,
        se3_counts.spatial_d1,
        se3_counts.spatial_d2,
        se3_counts.spatial_d3
    );
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batch_matches_serial_and_is_bitwise_deterministic() {
    let mut rng = Rng64(0xBADC_0FFE);
    let r_poses = make_so3_poses(&mut rng, 10, 0.2, 1.2);
    let t_poses = make_se3_poses(&mut rng, 10, 0.2, 1.2);
    let so3_sp = SO3Spline::uniform_clamped(3, r_poses).unwrap();
    let se3_sp = SE3Spline::uniform_clamped(3, t_poses).unwrap();

    let n_samples = 600usize;
    let params: Vec<f64> = (0..n_samples)
        .map(|i| i as f64 / (n_samples - 1) as f64)
        .collect();

    let mut ws_r = so3_sp.workspace().unwrap();
    let mut serial_r = vec![
        SO3Jet {
            pose: SO3::identity(),
            vel: [0.0; 3],
            acc: [0.0; 3],
            jerk: [0.0; 3],
        };
        n_samples
    ];
    so3_sp
        .eval_jets_batch_with_workspace_into(&params, 3, &mut serial_r, &mut ws_r)
        .unwrap();

    let mut par_r1 = serial_r.clone();
    let mut par_r2 = serial_r.clone();
    so3_sp
        .eval_jets_batch_into(&params, 3, &mut par_r1)
        .unwrap();
    so3_sp
        .eval_jets_batch_into(&params, 3, &mut par_r2)
        .unwrap();
    assert_eq!(par_r1, par_r2);
    assert_eq!(par_r1, serial_r);

    let mut par_poses_r = vec![SO3::identity(); n_samples];
    so3_sp.eval_batch_into(&params, &mut par_poses_r).unwrap();
    for (p_got, s_ref) in par_poses_r.iter().zip(serial_r.iter()) {
        assert_eq!(*p_got, s_ref.pose);
    }

    let mut ws_t = se3_sp.workspace().unwrap();
    let mut serial_t = vec![
        SE3Jet {
            pose: SE3::identity(),
            vel: [0.0; 6],
            acc: [0.0; 6],
            jerk: [0.0; 6],
        };
        n_samples
    ];
    se3_sp
        .eval_jets_batch_with_workspace_into(&params, 3, &mut serial_t, &mut ws_t)
        .unwrap();

    let mut par_t1 = serial_t.clone();
    let mut par_t2 = serial_t.clone();
    se3_sp
        .eval_jets_batch_into(&params, 3, &mut par_t1)
        .unwrap();
    se3_sp
        .eval_jets_batch_into(&params, 3, &mut par_t2)
        .unwrap();
    assert_eq!(par_t1, par_t2);
    assert_eq!(par_t1, serial_t);

    let mut par_poses_t = vec![SE3::identity(); n_samples];
    se3_sp.eval_batch_into(&params, &mut par_poses_t).unwrap();
    for (p_got, s_ref) in par_poses_t.iter().zip(serial_t.iter()) {
        assert_eq!(*p_got, s_ref.pose);
    }
}
