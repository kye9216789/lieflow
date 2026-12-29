#![cfg(feature = "diff")]
use lieflow_core::{SE3JetCotangent, SplitSE3Spline, SE3};

#[test]
fn split_moving_query_adjoint_and_central_difference() {
    let ctrl: Vec<_> = (0..8)
        .map(|i| SE3::exp(&std::array::from_fn(|j| 0.2 * ((i * 6 + j) as f64).sin())).unwrap())
        .collect();
    let d: Vec<[f64; 6]> = (0..8)
        .map(|i| std::array::from_fn(|j| ((i * 6 + j) as f64).cos()))
        .collect();
    let s = SplitSE3Spline::uniform_clamped(4, ctrl.clone()).unwrap();
    let u = 0.36;
    let du = 0.2;
    let h = 1e-6;
    let shifted = |h: f64| {
        let poses = ctrl
            .iter()
            .zip(&d)
            .map(|(t, x)| {
                SE3::from_rot_trans(
                    t.rotation()
                        .rplus(&std::array::from_fn(|i| h * x[i + 3]))
                        .unwrap(),
                    std::array::from_fn(|i| t.translation()[i] + h * x[i]),
                )
                .unwrap()
            })
            .collect();
        SplitSE3Spline::uniform_clamped(4, poses)
            .unwrap()
            .eval_jet(u + h * du, 3)
            .unwrap()
    };
    let a = shifted(h);
    let b = shifted(-h);
    let (y, dy) = s.jvp_jet(u, 3, &d, du).unwrap();
    let bar = SE3JetCotangent {
        pose: [0.37; 6],
        vel: [0.43; 6],
        acc: [-0.18; 6],
        jerk: [0.05; 6],
    };
    let (_, g, gu) = s.vjp_jet(u, 3, &bar).unwrap();
    let dot = |x: [f64; 6], y: [f64; 6]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let lhs = dot(dy.pose, bar.pose)
        + dot(dy.vel, bar.vel)
        + dot(dy.acc, bar.acc)
        + dot(dy.jerk, bar.jerk);
    let rhs = du * gu + g.iter().zip(&d).map(|(&x, &y)| dot(x, y)).sum::<f64>();
    assert!((lhs - rhs).abs() < 1e-10);
    let pose = |x: SE3| {
        let w = x.rotation().rminus(&y.pose.rotation());
        let [a, b, c] = x.translation();
        [a, b, c, w[0], w[1], w[2]]
    };
    for (plus, minus, expected) in [
        (pose(a.pose), pose(b.pose), dy.pose),
        (a.vel, b.vel, dy.vel),
        (a.acc, b.acc, dy.acc),
        (a.jerk, b.jerk, dy.jerk),
    ] {
        for i in 0..6 {
            let fd = (plus[i] - minus[i]) / (2. * h);
            assert!((fd - expected[i]).abs() < 1e-6, "{fd} vs {}", expected[i])
        }
    }
}

#[test]
fn split_projection_overflow_is_atomic() {
    let ctrl = (0..25)
        .map(|i| SE3::exp(&[i as f64, 0.2, 0.1, 0.02 * i as f64, -0.1, 0.05]).unwrap())
        .collect();
    let s = SplitSE3Spline::uniform_clamped(20, ctrl).unwrap();
    let mut ws = s.diff_workspace().unwrap();
    let mut bars = [SE3JetCotangent::default(); 300];
    bars[299].jerk = [f64::MAX; 6];
    let mut g = [[17.; 6]; 25];
    let mut gu = [-5.; 300];
    let result =
        s.vjp_jets_batch_with_workspace_into(&[0.31; 300], 3, &bars, &mut g, &mut gu, &mut ws);
    assert_eq!(g, [[17.; 6]; 25]);
    assert_eq!(gu, [-5.; 300]);
    assert_eq!(result, Err(lieflow_core::LieError::NumericalOverflow));
}
