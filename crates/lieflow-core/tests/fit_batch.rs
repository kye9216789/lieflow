#![cfg(all(feature = "diff", feature = "linalg"))]

use lieflow_core::{uniform_clamped_knots, FitOptions, SE3Spline, SO3Spline, SplitSE3Spline, SE3};

#[test]
fn independent_fit_parity() {
    let k = uniform_clamped_knots(3, 6).unwrap();
    let u: Vec<_> = (0..12).map(|i| i as f64 / 11.).collect();
    let poses: Vec<_> = (0..96)
        .map(|i| {
            let t = i as f64 / 32.;
            SE3::exp(&[t, t.sin(), -t, t.cos(), 0.2 * t, t.sin()]).unwrap()
        })
        .collect();
    let rotations: Vec<_> = poses.iter().map(SE3::rotation).collect();
    let weights: Vec<_> = (0..96).map(|i| 1. + (i % 5) as f64).collect();
    let options = FitOptions {
        pin_start: 1,
        pin_end: 1,
        smoothness_weight: 0.1,
        ..Default::default()
    };
    macro_rules! check {
        ($s:ty,$values:ident) => {{
            let init: Vec<_> = $values.iter().step_by(2).copied().collect();
            let fits =
                <$s>::fit_lsq_batch(3, &k, &u, &$values, Some(&init), Some(&weights), options)
                    .unwrap();
            assert_eq!(fits.len(), 8);
            for (i, fit) in fits.iter().enumerate() {
                let rows = i * 12..(i + 1) * 12;
                let single = <$s>::fit_lsq(
                    3,
                    k.clone(),
                    &u,
                    &$values[rows.clone()],
                    Some(&init[i * 6..(i + 1) * 6]),
                    Some(&weights[rows]),
                    options,
                )
                .unwrap();
                assert_eq!(fit.spline.control_poses(), single.spline.control_poses());
                assert_eq!(fit.iterations, single.iterations);
                assert_eq!(fit.converged, single.converged);
                assert_eq!(fit.final_cost.to_bits(), single.final_cost.to_bits());
                assert_eq!(fit.grad_norm.to_bits(), single.grad_norm.to_bits());
            }
            assert!(
                <$s>::fit_lsq_batch(3, &k, &u, &[], Some(&[]), None, options)
                    .unwrap()
                    .is_empty()
            );
            assert!(<$s>::fit_lsq_batch(3, &k, &u, &[], None, None, options).is_err());
            assert!(
                <$s>::fit_lsq_batch(3, &k, &u, &$values[..95], Some(&init), None, options).is_err()
            );
        }};
    }
    check!(SE3Spline, poses);
    check!(SplitSE3Spline, poses);
    check!(SO3Spline, rotations);
}

#[test]
fn automatic_boundary_controls() {
    let k = uniform_clamped_knots(3, 6).unwrap();
    let u: Vec<_> = (0..15).map(|i| i as f64 / 14.).collect();
    let poses: Vec<_> = u
        .iter()
        .map(|&t| SE3::exp(&[t, 0., 0., t, 0., 0.]).unwrap())
        .collect();
    let rotations: Vec<_> = poses.iter().map(SE3::rotation).collect();
    macro_rules! check {
        ($s:ty,$values:ident) => {
            for (pin_start, pin_end) in [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2)] {
                let options = FitOptions {
                    pin_start,
                    pin_end,
                    ..Default::default()
                };
                let single = <$s>::fit_lsq(3, k.clone(), &u, &$values, None, None, options);
                let batch = <$s>::fit_lsq_batch(3, &k, &u, &$values, None, None, options);
                if pin_start > 1 || pin_end > 1 {
                    assert!(matches!(single, Err(lieflow_core::LieError::InvalidDomain)));
                    assert!(matches!(batch, Err(lieflow_core::LieError::InvalidDomain)));
                    continue;
                }
                for fit in [single.unwrap(), batch.unwrap().remove(0)] {
                    assert!(fit.converged);
                    let c = fit.spline.control_poses();
                    if pin_start == 1 {
                        assert_eq!(c[0], $values[0]);
                    }
                    if pin_end == 1 {
                        assert_eq!(c.last(), $values.last());
                    }
                }
            }
        };
    }
    check!(SO3Spline, rotations);
    check!(SE3Spline, poses);
    check!(SplitSE3Spline, poses);
}
