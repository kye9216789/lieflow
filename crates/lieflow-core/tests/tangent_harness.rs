use std::f64::consts::PI;

use lieflow_core::{LieError, SE3, SO3};

const EPS: f64 = f64::EPSILON;
const OPTIMAL_STEP: f64 = 6.055_454_452_393_343e-6;
const THEORETICAL_FLOOR: f64 = 3.666_852_862_501_036e-11;
const FLOOR_FACTOR: f64 = 25.0;

trait TangentManifold<const N: usize>: Copy {
    fn rplus(&self, delta: &[f64; N]) -> Result<Self, LieError>;
    fn rminus(&self, other: &Self) -> Result<[f64; N], LieError>;
}

trait LeftTangentManifold<const N: usize>: Copy {
    fn lplus(&self, delta: &[f64; N]) -> Result<Self, LieError>;
    fn lminus(&self, other: &Self) -> Result<[f64; N], LieError>;
}

impl TangentManifold<3> for SO3 {
    fn rplus(&self, delta: &[f64; 3]) -> Result<Self, LieError> {
        SO3::rplus(self, delta)
    }

    fn rminus(&self, other: &Self) -> Result<[f64; 3], LieError> {
        Ok(SO3::rminus(self, other))
    }
}

impl LeftTangentManifold<3> for SO3 {
    fn lplus(&self, delta: &[f64; 3]) -> Result<Self, LieError> {
        SO3::lplus(delta, self)
    }

    fn lminus(&self, other: &Self) -> Result<[f64; 3], LieError> {
        Ok(SO3::lminus(self, other))
    }
}

impl TangentManifold<6> for SE3 {
    fn rplus(&self, delta: &[f64; 6]) -> Result<Self, LieError> {
        SE3::rplus(self, delta)
    }

    fn rminus(&self, other: &Self) -> Result<[f64; 6], LieError> {
        SE3::rminus(self, other)
    }
}

impl LeftTangentManifold<6> for SE3 {
    fn lplus(&self, delta: &[f64; 6]) -> Result<Self, LieError> {
        SE3::lplus(delta, self)
    }

    fn lminus(&self, other: &Self) -> Result<[f64; 6], LieError> {
        SE3::lminus(self, other)
    }
}

impl<const N: usize> TangentManifold<N> for [f64; N] {
    fn rplus(&self, delta: &[f64; N]) -> Result<Self, LieError> {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self[i] + delta[i];
        }
        Ok(out)
    }

    fn rminus(&self, other: &Self) -> Result<[f64; N], LieError> {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self[i] - other[i];
        }
        Ok(out)
    }
}

impl<const N: usize> LeftTangentManifold<N> for [f64; N] {
    fn lplus(&self, delta: &[f64; N]) -> Result<Self, LieError> {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self[i] + delta[i];
        }
        Ok(out)
    }

    fn lminus(&self, other: &Self) -> Result<[f64; N], LieError> {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self[i] - other[i];
        }
        Ok(out)
    }
}

fn central_diff_right<const IN: usize, const OUT: usize, X, Y, F>(
    x: X,
    h: f64,
    f: F,
) -> Result<[[f64; IN]; OUT], LieError>
where
    X: TangentManifold<IN>,
    Y: TangentManifold<OUT>,
    F: Fn(X) -> Result<Y, LieError>,
{
    let y0 = f(x)?;
    let mut jac = [[0.0; IN]; OUT];
    for j in 0..IN {
        let mut dp = [0.0; IN];
        let mut dm = [0.0; IN];
        dp[j] = h;
        dm[j] = -h;
        let yp = f(x.rplus(&dp)?)?;
        let ym = f(x.rplus(&dm)?)?;
        let diff_p = yp.rminus(&y0)?;
        let diff_m = ym.rminus(&y0)?;
        for i in 0..OUT {
            jac[i][j] = (diff_p[i] - diff_m[i]) / (2.0 * h);
        }
    }
    Ok(jac)
}

fn central_diff_left<const IN: usize, const OUT: usize, X, Y, F>(
    x: X,
    h: f64,
    f: F,
) -> Result<[[f64; IN]; OUT], LieError>
where
    X: LeftTangentManifold<IN>,
    Y: LeftTangentManifold<OUT>,
    F: Fn(X) -> Result<Y, LieError>,
{
    let y0 = f(x)?;
    let mut jac = [[0.0; IN]; OUT];
    for j in 0..IN {
        let mut dp = [0.0; IN];
        let mut dm = [0.0; IN];
        dp[j] = h;
        dm[j] = -h;
        let yp = f(x.lplus(&dp)?)?;
        let ym = f(x.lplus(&dm)?)?;
        let diff_p = yp.lminus(&y0)?;
        let diff_m = ym.lminus(&y0)?;
        for i in 0..OUT {
            jac[i][j] = (diff_p[i] - diff_m[i]) / (2.0 * h);
        }
    }
    Ok(jac)
}

fn mat_frob_norm<const M: usize, const N: usize>(a: &[[f64; N]; M]) -> f64 {
    let mut s = 0.0;
    for row in a {
        for &v in row {
            s += v * v;
        }
    }
    s.sqrt()
}

fn mat_frob_diff<const M: usize, const N: usize>(a: &[[f64; N]; M], b: &[[f64; N]; M]) -> f64 {
    let mut s = 0.0;
    for i in 0..M {
        for j in 0..N {
            let d = a[i][j] - b[i][j];
            s += d * d;
        }
    }
    s.sqrt()
}

fn assert_jvp_vjp_symmetry<const M: usize, const N: usize>(
    j: &[[f64; N]; M],
    v: &[f64; N],
    w: &[f64; M],
) {
    let mut jv = [0.0; M];
    for (jv_i, row) in jv.iter_mut().zip(j.iter()) {
        for (&entry, &vk) in row.iter().zip(v.iter()) {
            *jv_i += entry * vk;
        }
    }
    let mut jtw = [0.0; N];
    for (row, &wi) in j.iter().zip(w.iter()) {
        for (jtw_k, &entry) in jtw.iter_mut().zip(row.iter()) {
            *jtw_k += entry * wi;
        }
    }
    let lhs: f64 = (0..M).map(|i| jv[i] * w[i]).sum();
    let rhs: f64 = (0..N).map(|k| v[k] * jtw[k]).sum();
    let scale = 1.0 + mat_frob_norm(j) * vec_norm(v) * vec_norm(w);
    assert!(
        (lhs - rhs).abs() <= 32.0 * EPS * scale,
        "JVP/VJP mismatch: lhs={lhs:e} rhs={rhs:e} diff={:e}",
        (lhs - rhs).abs()
    );
}

fn vec_norm<const N: usize>(v: &[f64; N]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn assert_second_order_and_floor<const IN: usize, const OUT: usize, X, Y, F>(
    name: &str,
    x: X,
    analytic: &[[f64; IN]; OUT],
    v: &[f64; IN],
    w: &[f64; OUT],
    f: F,
) where
    X: TangentManifold<IN>,
    Y: TangentManifold<OUT>,
    F: Fn(X) -> Result<Y, LieError>,
{
    assert_jvp_vjp_symmetry(analytic, v, w);

    let scale = 1.0 + mat_frob_norm(analytic);
    let fd_opt = central_diff_right(x, OPTIMAL_STEP, &f).unwrap();
    let err_opt = mat_frob_diff(analytic, &fd_opt);
    let limit = (FLOOR_FACTOR * THEORETICAL_FLOOR * scale).min(1e-9 * scale);
    assert!(
        err_opt <= limit,
        "{name}: err at h* = {err_opt:e} exceeds limit {limit:e} (scale={scale:e})"
    );

    let e3 = mat_frob_diff(analytic, &central_diff_right(x, 1e-3, &f).unwrap());
    let e4 = mat_frob_diff(analytic, &central_diff_right(x, 1e-4, &f).unwrap());
    let e5 = mat_frob_diff(analytic, &central_diff_right(x, 1e-5, &f).unwrap());

    if e4 > 1e-9 * scale {
        let ratio_34 = e3 / e4;
        assert!(
            (80.0..=125.0).contains(&ratio_34),
            "{name}: O(h^2) ratio e(1e-3)/e(1e-4) = {ratio_34} (e3={e3:e}, e4={e4:e})"
        );
    }
    if e5 > 1e-9 * scale {
        let ratio_45 = e4 / e5;
        assert!(
            (80.0..=125.0).contains(&ratio_45),
            "{name}: O(h^2) ratio e(1e-4)/e(1e-5) = {ratio_45} (e4={e4:e}, e5={e5:e})"
        );
    }
}

fn assert_left_second_order_and_floor<const IN: usize, const OUT: usize, X, Y, F>(
    name: &str,
    x: X,
    analytic: &[[f64; IN]; OUT],
    v: &[f64; IN],
    w: &[f64; OUT],
    f: F,
) where
    X: LeftTangentManifold<IN>,
    Y: LeftTangentManifold<OUT>,
    F: Fn(X) -> Result<Y, LieError>,
{
    assert_jvp_vjp_symmetry(analytic, v, w);

    let scale = 1.0 + mat_frob_norm(analytic);
    let fd_opt = central_diff_left(x, OPTIMAL_STEP, &f).unwrap();
    let err_opt = mat_frob_diff(analytic, &fd_opt);
    let limit = (FLOOR_FACTOR * THEORETICAL_FLOOR * scale).min(1e-9 * scale);
    assert!(
        err_opt <= limit,
        "{name}: left err at h* = {err_opt:e} exceeds limit {limit:e} (scale={scale:e})"
    );

    let e3 = mat_frob_diff(analytic, &central_diff_left(x, 1e-3, &f).unwrap());
    let e4 = mat_frob_diff(analytic, &central_diff_left(x, 1e-4, &f).unwrap());
    let e5 = mat_frob_diff(analytic, &central_diff_left(x, 1e-5, &f).unwrap());

    if e4 > 1e-9 * scale {
        let ratio_34 = e3 / e4;
        assert!(
            (80.0..=125.0).contains(&ratio_34),
            "{name}: left O(h^2) ratio e(1e-3)/e(1e-4) = {ratio_34}"
        );
    }
    if e5 > 1e-9 * scale {
        let ratio_45 = e4 / e5;
        assert!(
            (80.0..=125.0).contains(&ratio_45),
            "{name}: left O(h^2) ratio e(1e-4)/e(1e-5) = {ratio_45}"
        );
    }
}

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

    fn vec6(&mut self, bound: f64) -> [f64; 6] {
        [
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
        ]
    }
}

#[test]
fn verify_theoretical_constants() {
    assert!((OPTIMAL_STEP - EPS.cbrt()).abs() <= 4.0 * EPS);
    assert!((THEORETICAL_FLOOR - EPS.powf(2.0 / 3.0)).abs() <= 4.0 * EPS);
}

#[test]
fn verify_all_so3_analytic_jacobians() {
    let mut rng = Rng64(0xABCD_1001);
    let test_angles = [0.0, 1e-7, 1e-4, 0.4, 0.8, 1.7, PI - 2e-2, PI - 5e-3];

    for &angle in &test_angles {
        let axis = rng.unit3();
        let omega = [axis[0] * angle, axis[1] * angle, axis[2] * angle];
        let r1 = SO3::exp(&omega).unwrap();

        let axis2 = rng.unit3();
        let angle2 = rng.uniform(0.1, 2.2);
        let r2 = SO3::exp(&[axis2[0] * angle2, axis2[1] * angle2, axis2[2] * angle2]).unwrap();

        let delta = [
            axis2[0] * angle.min(2.8),
            axis2[1] * angle.min(2.8),
            axis2[2] * angle.min(2.8),
        ];
        let p = rng.vec3(3.0);
        let v = rng.vec3(1.0);
        let w = rng.vec3(1.0);

        let jr = SO3::right_jacobian(&omega).unwrap();
        assert_second_order_and_floor("SO3::exp (Jr)", omega, &jr, &v, &w, |x| SO3::exp(&x));

        let jl = SO3::left_jacobian(&omega).unwrap();
        assert_left_second_order_and_floor("SO3::exp (Jl)", omega, &jl, &v, &w, |x| SO3::exp(&x));

        let jr_inv = SO3::right_jacobian_inv(&r1.log()).unwrap();
        assert_second_order_and_floor("SO3::log (Jr_inv)", r1, &jr_inv, &v, &w, |r| Ok(r.log()));

        let jl_inv = SO3::left_jacobian_inv(&r1.log()).unwrap();
        assert_left_second_order_and_floor("SO3::log (Jl_inv)", r1, &jl_inv, &v, &w, |r| {
            Ok(r.log())
        });

        let j_comp_l = r1.jacobian_compose_lhs(&r2);
        assert_second_order_and_floor("SO3::compose lhs", r1, &j_comp_l, &v, &w, |r| {
            Ok(r.compose(&r2))
        });

        let j_comp_r = SO3::jacobian_compose_rhs();
        assert_second_order_and_floor("SO3::compose rhs", r2, &j_comp_r, &v, &w, |r| {
            Ok(r1.compose(&r))
        });

        let j_inv = r1.jacobian_inverse();
        assert_second_order_and_floor("SO3::inverse", r1, &j_inv, &v, &w, |r| Ok(r.inverse()));

        let j_act_rot = r1.jacobian_act_rot(&p);
        assert_second_order_and_floor("SO3::act rot", r1, &j_act_rot, &v, &w, |r| Ok(r.act(&p)));

        let j_act_pt = r1.jacobian_act_point();
        assert_second_order_and_floor("SO3::act point", p, &j_act_pt, &v, &w, |pt| Ok(r1.act(&pt)));

        let j_rplus_l = SO3::jacobian_rplus_lhs(&delta).unwrap();
        assert_second_order_and_floor("SO3::rplus lhs", r1, &j_rplus_l, &v, &w, |r| {
            r.rplus(&delta)
        });

        let j_rplus_r = SO3::jacobian_rplus_rhs(&delta).unwrap();
        assert_second_order_and_floor("SO3::rplus rhs", delta, &j_rplus_r, &v, &w, |d| {
            r1.rplus(&d)
        });

        let r_near = r1.rplus(&[0.2, -0.3, 0.4]).unwrap();
        let j_rminus_l = r_near.jacobian_rminus_lhs(&r1).unwrap();
        assert_second_order_and_floor("SO3::rminus lhs", r_near, &j_rminus_l, &v, &w, |r| {
            Ok(r.rminus(&r1))
        });

        let j_rminus_r = r_near.jacobian_rminus_rhs(&r1).unwrap();
        assert_second_order_and_floor("SO3::rminus rhs", r1, &j_rminus_r, &v, &w, |r| {
            Ok(r_near.rminus(&r))
        });

        let j_lplus_l = SO3::jacobian_lplus_lhs(&delta).unwrap();
        assert_left_second_order_and_floor("SO3::lplus lhs", delta, &j_lplus_l, &v, &w, |d| {
            SO3::lplus(&d, &r1)
        });

        let j_lplus_r = SO3::jacobian_lplus_rhs(&delta).unwrap();
        assert_left_second_order_and_floor("SO3::lplus rhs", r1, &j_lplus_r, &v, &w, |r| {
            SO3::lplus(&delta, &r)
        });

        let r_left_near = SO3::lplus(&[0.2, -0.3, 0.4], &r1).unwrap();
        let j_lminus_l = r_left_near.jacobian_lminus_lhs(&r1).unwrap();
        assert_left_second_order_and_floor(
            "SO3::lminus lhs",
            r_left_near,
            &j_lminus_l,
            &v,
            &w,
            |r| Ok(r.lminus(&r1)),
        );

        let j_lminus_r = r_left_near.jacobian_lminus_rhs(&r1).unwrap();
        assert_left_second_order_and_floor("SO3::lminus rhs", r1, &j_lminus_r, &v, &w, |r| {
            Ok(r_left_near.lminus(&r))
        });
    }
}

#[test]
fn verify_all_se3_analytic_jacobians() {
    let mut rng = Rng64(0xABCD_2002);
    let test_angles = [0.0, 1e-7, 1e-4, 0.4, 0.8, 1.7, PI - 2e-2, PI - 5e-3];

    for &angle in &test_angles {
        let axis = rng.unit3();
        let rho = rng.vec3(2.0);
        let xi = [
            rho[0],
            rho[1],
            rho[2],
            axis[0] * angle,
            axis[1] * angle,
            axis[2] * angle,
        ];
        let t1 = SE3::exp(&xi).unwrap();

        let axis2 = rng.unit3();
        let angle2 = rng.uniform(0.1, 2.2);
        let rho2 = rng.vec3(2.0);
        let t2 = SE3::exp(&[
            rho2[0],
            rho2[1],
            rho2[2],
            axis2[0] * angle2,
            axis2[1] * angle2,
            axis2[2] * angle2,
        ])
        .unwrap();

        let delta = [
            rho2[0] * 0.5,
            rho2[1] * 0.5,
            rho2[2] * 0.5,
            axis2[0] * angle.min(2.8),
            axis2[1] * angle.min(2.8),
            axis2[2] * angle.min(2.8),
        ];
        let p = rng.vec3(3.0);
        let v6 = rng.vec6(1.0);
        let w6 = rng.vec6(1.0);
        let v3 = rng.vec3(1.0);
        let w3 = rng.vec3(1.0);

        let jr = SE3::right_jacobian(&xi).unwrap();
        assert_second_order_and_floor("SE3::exp (Jr)", xi, &jr, &v6, &w6, |x| SE3::exp(&x));

        let jl = SE3::left_jacobian(&xi).unwrap();
        assert_left_second_order_and_floor("SE3::exp (Jl)", xi, &jl, &v6, &w6, |x| SE3::exp(&x));

        let log_t1 = t1.log().unwrap();
        let jr_inv = SE3::right_jacobian_inv(&log_t1).unwrap();
        assert_second_order_and_floor("SE3::log (Jr_inv)", t1, &jr_inv, &v6, &w6, |t| t.log());

        let jl_inv = SE3::left_jacobian_inv(&log_t1).unwrap();
        assert_left_second_order_and_floor("SE3::log (Jl_inv)", t1, &jl_inv, &v6, &w6, |t| t.log());

        let j_comp_l = t1.jacobian_compose_lhs(&t2);
        assert_second_order_and_floor("SE3::compose lhs", t1, &j_comp_l, &v6, &w6, |t| {
            Ok(t.compose(&t2))
        });

        let j_comp_r = SE3::jacobian_compose_rhs();
        assert_second_order_and_floor("SE3::compose rhs", t2, &j_comp_r, &v6, &w6, |t| {
            Ok(t1.compose(&t))
        });

        let j_inv = t1.jacobian_inverse();
        assert_second_order_and_floor("SE3::inverse", t1, &j_inv, &v6, &w6, |t| Ok(t.inverse()));

        let j_act_t = t1.jacobian_act_transform(&p);
        assert_second_order_and_floor("SE3::act transform", t1, &j_act_t, &v6, &w3, |t| {
            Ok(t.act(&p))
        });

        let j_act_p = t1.jacobian_act_point();
        assert_second_order_and_floor(
            "SE3::act point",
            p,
            &j_act_p,
            &v3,
            &w3,
            |pt| Ok(t1.act(&pt)),
        );

        let j_rplus_l = SE3::jacobian_rplus_lhs(&delta).unwrap();
        assert_second_order_and_floor("SE3::rplus lhs", t1, &j_rplus_l, &v6, &w6, |t| {
            t.rplus(&delta)
        });

        let j_rplus_r = SE3::jacobian_rplus_rhs(&delta).unwrap();
        assert_second_order_and_floor("SE3::rplus rhs", delta, &j_rplus_r, &v6, &w6, |d| {
            t1.rplus(&d)
        });

        let t_near = t1.rplus(&[0.3, -0.4, 0.2, 0.2, -0.3, 0.4]).unwrap();
        let j_rminus_l = t_near.jacobian_rminus_lhs(&t1).unwrap();
        assert_second_order_and_floor("SE3::rminus lhs", t_near, &j_rminus_l, &v6, &w6, |t| {
            t.rminus(&t1)
        });

        let j_rminus_r = t_near.jacobian_rminus_rhs(&t1).unwrap();
        assert_second_order_and_floor("SE3::rminus rhs", t1, &j_rminus_r, &v6, &w6, |t| {
            t_near.rminus(&t)
        });

        let j_lplus_l = SE3::jacobian_lplus_lhs(&delta).unwrap();
        assert_left_second_order_and_floor("SE3::lplus lhs", delta, &j_lplus_l, &v6, &w6, |d| {
            SE3::lplus(&d, &t1)
        });

        let j_lplus_r = SE3::jacobian_lplus_rhs(&delta).unwrap();
        assert_left_second_order_and_floor("SE3::lplus rhs", t1, &j_lplus_r, &v6, &w6, |t| {
            SE3::lplus(&delta, &t)
        });

        let t_left_near = SE3::lplus(&[0.3, -0.4, 0.2, 0.2, -0.3, 0.4], &t1).unwrap();
        let j_lminus_l = t_left_near.jacobian_lminus_lhs(&t1).unwrap();
        assert_left_second_order_and_floor(
            "SE3::lminus lhs",
            t_left_near,
            &j_lminus_l,
            &v6,
            &w6,
            |t| t.lminus(&t1),
        );

        let j_lminus_r = t_left_near.jacobian_lminus_rhs(&t1).unwrap();
        assert_left_second_order_and_floor("SE3::lminus rhs", t1, &j_lminus_r, &v6, &w6, |t| {
            t_left_near.lminus(&t)
        });
    }
}
