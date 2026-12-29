use std::f64::consts::PI;
use std::panic::catch_unwind;

#[cfg(all(feature = "diff", feature = "linalg"))]
use lieflow_core::{csr_to_faer_csc, CsrMatrix};
use lieflow_core::{BasisError, LieError, SE3Jet, SE3Spline, SO3Jet, SO3Spline, Side, SE3, SO3};
#[cfg(feature = "diff")]
use lieflow_core::{SE3JetCotangent, SO3JetCotangent};

#[test]
fn adversarial_so3_zero_panic_and_clean_errors() {
    let subnormal = f64::from_bits(1);
    let half_min = f64::MIN_POSITIVE * 0.5;
    let bad_scalars = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

    let result = catch_unwind(|| {
        assert_eq!(
            SO3::from_quaternion(0.0, 0.0, 0.0, 0.0),
            Err(LieError::ZeroNormQuaternion)
        );
        assert_eq!(
            SO3::from_quaternion(subnormal, 0.0, 0.0, 0.0),
            Err(LieError::ZeroNormQuaternion)
        );
        assert_eq!(
            SO3::from_quaternion(half_min, half_min, 0.0, 0.0),
            Err(LieError::ZeroNormQuaternion)
        );
        assert_eq!(
            SO3::from_quaternion(f64::MAX, 0.0, 0.0, 0.0),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SO3::from_quaternion(f64::MIN, f64::MAX, 0.0, 0.0),
            Err(LieError::NonFiniteInput)
        );

        for &s in &bad_scalars {
            assert_eq!(
                SO3::from_quaternion(s, 0.0, 0.0, 0.0),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(SO3::exp(&[s, 0.0, 0.0]), Err(LieError::NonFiniteInput));
            assert_eq!(
                SO3::left_jacobian(&[0.0, s, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SO3::right_jacobian(&[0.0, 0.0, s]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SO3::left_jacobian_inv(&[s, 0.0, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SO3::right_jacobian_inv(&[0.0, s, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            m[1][2] = s;
            assert_eq!(SO3::from_matrix(&m), Err(LieError::NonFiniteInput));
        }

        assert_eq!(
            SO3::exp(&[f64::MAX, f64::MAX, f64::MAX]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SO3::left_jacobian(&[f64::MAX, f64::MAX, f64::MAX]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SO3::left_jacobian_inv(&[f64::MAX, f64::MAX, f64::MAX]),
            Err(LieError::NonFiniteInput)
        );

        let r_max = SO3::exp(&[f64::MAX, 0.0, 0.0]).unwrap();
        assert!(r_max.quaternion().iter().all(|x| x.is_finite()));

        assert_eq!(SO3::exp(&[1e80, 1e80, 0.0]), Err(LieError::InvalidDomain));
        assert_eq!(SO3::exp(&[1e308, 1e308, 0.0]), Err(LieError::InvalidDomain));
        assert_eq!(
            SO3::left_jacobian(&[1e80, 1e80, 0.0]),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SO3::left_jacobian_inv(&[1e308, 1e308, 0.0]),
            Err(LieError::InvalidDomain)
        );

        let qz = SO3::from_quaternion(0.0, 0.0, 0.0, 1.0).unwrap();
        assert_eq!(qz.act(&[1e308, 0.0, 0.0]), [-1e308, 0.0, 0.0]);
        assert_eq!(SO3::vee(&SO3::hat(&[1e308, 0.0, 0.0])), [1e308, 0.0, 0.0]);

        let r_sub = SO3::exp(&[subnormal, -subnormal, half_min]).unwrap();
        assert!(r_sub.quaternion().iter().all(|x| x.is_finite()));
        assert!(r_sub.log().iter().all(|x| x.is_finite()));

        let reflection = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            SO3::from_matrix(&reflection),
            Err(LieError::InvalidRotationMatrix { det, .. }) if (det + 1.0).abs() < 1e-12
        ));

        let neg_identity = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        assert!(matches!(
            SO3::from_matrix(&neg_identity),
            Err(LieError::InvalidRotationMatrix { det, .. }) if (det + 1.0).abs() < 1e-12
        ));

        let scaled = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        assert!(matches!(
            SO3::from_matrix(&scaled),
            Err(LieError::InvalidRotationMatrix { .. })
        ));

        let shear = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            SO3::from_matrix(&shear),
            Err(LieError::InvalidRotationMatrix { .. })
        ));

        assert!(matches!(
            SO3::left_jacobian_inv(&[2.0 * PI, 0.0, 0.0]),
            Err(LieError::JacobianSingularity { .. })
        ));
    });

    assert!(
        result.is_ok(),
        "unexpected panic during adversarial SO3 torture"
    );
}

#[test]
fn adversarial_se3_zero_panic_and_clean_errors() {
    let subnormal = f64::from_bits(1);
    let bad_scalars = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

    let result = catch_unwind(|| {
        for &s in &bad_scalars {
            assert_eq!(
                SE3::from_rot_trans(SO3::identity(), [s, 0.0, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SE3::exp(&[s, 0.0, 0.0, 0.0, 0.0, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SE3::exp(&[0.0, 0.0, 0.0, 0.0, s, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SE3::left_jacobian(&[0.0, 0.0, s, 0.0, 0.0, 0.0]),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                SE3::left_jacobian_inv(&[0.0, 0.0, 0.0, 0.0, 0.0, s]),
                Err(LieError::NonFiniteInput)
            );
            let mut m = SE3::identity().to_matrix();
            m[0][3] = s;
            assert_eq!(SE3::from_matrix(&m), Err(LieError::NonFiniteInput));
        }

        assert_eq!(
            SE3::exp(&[0.0, 0.0, 0.0, f64::MAX, f64::MAX, f64::MAX]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3::left_jacobian(&[f64::MAX, 0.0, 0.0, 1.0, 0.0, 0.0]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3::left_jacobian_inv(&[f64::MAX, 0.0, 0.0, 1.0, 0.0, 0.0]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3::exp(&[1.0, 0.0, 0.0, 1e80, 1e80, 0.0]),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SE3::left_jacobian(&[1.0, 0.0, 0.0, 1e308, 1e308, 0.0]),
            Err(LieError::InvalidDomain)
        );

        let qz = SO3::from_quaternion(0.0, 0.0, 0.0, 1.0).unwrap();
        let t_big = SE3::from_rot_trans(qz, [1e308, 0.0, 0.0]).unwrap();
        assert_eq!(t_big.inverse().translation(), [1e308, 0.0, 0.0]);
        assert_eq!(
            SE3::vee(&SE3::hat(&[1e308, 0.0, 0.0, 1e308, 0.0, 0.0])),
            [1e308, 0.0, 0.0, 1e308, 0.0, 0.0]
        );
        let t_id_big = SE3::from_rot_trans(SO3::identity(), [1e308, 0.0, 0.0]).unwrap();
        assert_eq!(
            t_id_big.rplus(&[1e308, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3::lplus(&[1e308, 0.0, 0.0, 0.0, 0.0, 0.0], &t_id_big),
            Err(LieError::NonFiniteInput)
        );

        let t_sub = SE3::exp(&[subnormal, 0.0, -subnormal, subnormal, 0.0, 0.0]).unwrap();
        assert!(t_sub.log().unwrap().iter().all(|x| x.is_finite()));

        let bad_bottom_rows = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1e-3, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
        ];
        for row in bad_bottom_rows {
            let mut m = SE3::identity().to_matrix();
            m[3] = row;
            assert_eq!(SE3::from_matrix(&m), Err(LieError::InvalidTransformMatrix));
        }

        let mut reflection = SE3::identity().to_matrix();
        reflection[0][0] = -1.0;
        assert!(matches!(
            SE3::from_matrix(&reflection),
            Err(LieError::InvalidRotationMatrix { .. })
        ));

        assert!(matches!(
            SE3::left_jacobian_inv(&[1.0, 2.0, 3.0, 0.0, 0.0, 2.0 * PI]),
            Err(LieError::JacobianSingularity { .. })
        ));
    });

    assert!(
        result.is_ok(),
        "unexpected panic during adversarial SE3 torture"
    );
}

#[test]
fn adversarial_spline_zero_panic_and_clean_errors() {
    let result = catch_unwind(|| {
        let r_poses = vec![
            SO3::identity(),
            SO3::exp(&[0.2, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.3, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.0, 0.4]).unwrap(),
        ];
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| SE3::from_rot_trans(r, [i as f64, 0.0, 0.0]).unwrap())
            .collect();

        assert_eq!(
            SO3Spline::uniform_clamped(0, r_poses.clone()),
            Err(LieError::InvalidDegree { degree: 0 })
        );
        assert_eq!(
            SE3Spline::uniform_clamped(0, t_poses.clone()),
            Err(LieError::InvalidDegree { degree: 0 })
        );
        assert_eq!(
            SO3Spline::uniform_clamped(3, r_poses[..3].to_vec()),
            Err(LieError::InsufficientControlPoses {
                min_required: 4,
                actual: 3
            })
        );
        assert_eq!(
            SE3Spline::uniform_clamped(3, t_poses[..3].to_vec()),
            Err(LieError::InsufficientControlPoses {
                min_required: 4,
                actual: 3
            })
        );
        assert_eq!(
            SO3Spline::new(3, vec![0.0, 0.0, 1.0], r_poses.clone()),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0],
                r_poses.clone()
            ),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::new(
                3,
                vec![0.0, 0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0, 1.0],
                r_poses.clone()
            ),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::new(
                3,
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                r_poses.clone()
            ),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::uniform_open(3, r_poses.clone(), 0.0, 0.0),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::uniform_open(3, r_poses.clone(), -1.0, 0.0),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::uniform_open(3, r_poses.clone(), f64::NAN, 0.0),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3Spline::uniform_open(3, t_poses.clone(), 1.0, f64::INFINITY),
            Err(LieError::NonFiniteInput)
        );
        assert_eq!(
            SE3Spline::uniform_open(3, t_poses.clone(), 1e308, 0.0),
            Err(LieError::NonFiniteInput)
        );

        let sp_r = SO3Spline::uniform_clamped(3, r_poses.clone()).unwrap();
        let sp_t = SE3Spline::uniform_clamped(3, t_poses.clone()).unwrap();
        let other_r = SO3Spline::uniform_open(2, r_poses, 0.5, 0.0).unwrap();
        let mut ws_r = sp_r.workspace().unwrap();
        let mut ws_t = sp_t.workspace().unwrap();
        let mut ws_other = other_r.workspace().unwrap();

        for bad_u in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1e-9,
            1.0 + 1e-9,
        ] {
            assert!(matches!(
                sp_r.eval(bad_u),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_r.eval_jet(bad_u, 3),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_r.eval_with_workspace(bad_u, &mut ws_r),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_t.eval(bad_u),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_t.eval_jet_with_workspace(bad_u, 3, Side::Left, &mut ws_t),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            let mut out_r = [SO3::identity(); 1];
            assert!(matches!(
                sp_r.eval_batch_into(&[bad_u], &mut out_r),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            let mut out_t = [SE3::identity(); 1];
            assert!(matches!(
                sp_t.eval_batch_into(&[bad_u], &mut out_t),
                Err(LieError::ParameterOutOfRange { .. })
            ));
        }

        assert!(matches!(
            sp_r.eval_jet(0.5, 4),
            Err(LieError::Basis(BasisError::InvalidDerivativeOrder { .. }))
        ));
        assert!(matches!(
            sp_t.eval_jet_with_workspace(0.5, 4, Side::Right, &mut ws_t),
            Err(LieError::Basis(BasisError::InvalidDerivativeOrder { .. }))
        ));

        assert_eq!(
            sp_r.eval_jet_with_workspace(0.5, 2, Side::Right, &mut ws_other),
            Err(LieError::InvalidKnotVector)
        );

        let mut tiny_r = [SO3::identity(); 1];
        assert_eq!(
            sp_r.eval_batch_into(&[0.2, 0.5], &mut tiny_r),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );
        let mut tiny_jr = [SO3Jet {
            pose: SO3::identity(),
            vel: [0.0; 3],
            acc: [0.0; 3],
            jerk: [0.0; 3],
        }; 1];
        assert_eq!(
            sp_r.eval_jets_batch_into(&[0.2, 0.5], 2, &mut tiny_jr),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            sp_r.eval_jets_batch_with_workspace_into(&[0.2, 0.5], 2, &mut tiny_jr, &mut ws_r),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );

        let mut tiny_jt = [SE3Jet {
            pose: SE3::identity(),
            vel: [0.0; 6],
            acc: [0.0; 6],
            jerk: [0.0; 6],
        }; 1];
        assert_eq!(
            sp_t.eval_jets_batch_into(&[0.2, 0.5], 2, &mut tiny_jt),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            sp_t.eval_jets_batch_with_workspace_into(&[0.2, 0.5], 2, &mut tiny_jt, &mut ws_t),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );

        assert_eq!(
            SO3Spline::new(usize::MAX, vec![0.0, 1.0], vec![SO3::identity(); 4]),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );
        assert_eq!(
            SO3Spline::uniform_clamped(usize::MAX, vec![SO3::identity(); 4]),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );
        assert_eq!(
            SO3Spline::uniform_open(usize::MAX, vec![SO3::identity(); 4], 1.0, 0.0),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );
        assert_eq!(
            SE3Spline::new(usize::MAX, vec![0.0, 1.0], vec![SE3::identity(); 4]),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );
        assert_eq!(
            SE3Spline::uniform_clamped(usize::MAX, vec![SE3::identity(); 4]),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );
        assert_eq!(
            SE3Spline::uniform_open(usize::MAX, vec![SE3::identity(); 4], 1.0, 0.0),
            Err(LieError::InvalidDegree { degree: usize::MAX })
        );

        assert_eq!(
            SO3Spline::uniform_open(1, vec![SO3::identity(); 6], 1.6e-7, 1.7e9),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SE3Spline::uniform_open(1, vec![SE3::identity(); 6], 1.6e-7, 1.7e9),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SO3Spline::uniform_open(3, vec![SO3::identity(); 8], 0.75, 1e16),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            SE3Spline::uniform_open(3, vec![SE3::identity(); 8], 0.75, 1e16),
            Err(LieError::InvalidKnotVector)
        );

        let noncommuting_r = vec![
            SO3::identity(),
            SO3::exp(&[2.4, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, 2.4, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.0, 2.4]).unwrap(),
            SO3::exp(&[-2.4, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, -2.4, 0.0]).unwrap(),
        ];
        let sp_r_overflow = SO3Spline::uniform_open(3, noncommuting_r, 3e-103, 0.0).unwrap();
        let mut ws_r_ov = sp_r_overflow.workspace().unwrap();
        assert_eq!(
            sp_r_overflow.eval_jet(1.5e-103, 3),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(
            sp_r_overflow.eval_jet_with_workspace(1.5e-103, 3, Side::Right, &mut ws_r_ov),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );

        let poses_1e250 = vec![
            SE3::from_rot_trans(SO3::identity(), [0.0, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.5, 0.0, 0.0]).unwrap(), [1e250, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.0, 0.6, 0.0]).unwrap(), [0.0, 1e250, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.0, 0.0, 0.7]).unwrap(), [0.0, 0.0, 1e250]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.4, -0.5, 0.2]).unwrap(), [1e250, 1e250, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[-0.3, 0.4, 0.6]).unwrap(), [0.0, 1e250, 1e250]).unwrap(),
        ];
        let sp_t_250 = SE3Spline::uniform_open(3, poses_1e250, 1e-25, 0.0).unwrap();
        let mut ws_t_250 = sp_t_250.workspace().unwrap();
        assert_eq!(
            sp_t_250.eval_jet(0.5e-25, 3),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(
            sp_t_250.eval_jet_with_workspace(0.5e-25, 3, Side::Right, &mut ws_t_250),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );

        let rot_z90 = SO3::exp(&[0.0, 0.0, 0.5 * PI]).unwrap();
        let poses_1p6e308 = vec![
            SE3::from_rot_trans(SO3::identity(), [1.6e308, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(rot_z90, [1.6e308, 1.6e308, 0.0]).unwrap(),
            SE3::from_rot_trans(rot_z90, [1.6e308, 1.6e308, 0.0]).unwrap(),
            SE3::from_rot_trans(rot_z90, [1.6e308, 1.6e308, 0.0]).unwrap(),
        ];
        let sp_t_308 = SE3Spline::uniform_clamped(3, poses_1p6e308).unwrap();
        let mut ws_t_308 = sp_t_308.workspace().unwrap();
        assert_eq!(
            sp_t_308.eval_jet(0.2, 0),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(
            sp_t_308.eval_jet_with_workspace(0.2, 0, Side::Right, &mut ws_t_308),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );

        let poses_lin_308 = vec![
            SE3::from_rot_trans(SO3::identity(), [0.0, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::identity(), [1e308, 0.0, 0.0]).unwrap(),
        ];
        let sp_lin_308 = SE3Spline::uniform_open(1, poses_lin_308, 0.1, 0.0).unwrap();
        let mut ws_lin_308 = sp_lin_308.workspace().unwrap();
        assert_eq!(
            sp_lin_308.eval_jet(0.0, 1),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(
            sp_lin_308.eval_jet_with_workspace(0.0, 1, Side::Right, &mut ws_lin_308),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );

        let same_deg_diff_knots_r =
            SO3Spline::uniform_open(3, sp_r.control_poses().to_vec(), 0.25, 0.0).unwrap();
        let mut ws_same_deg_r = same_deg_diff_knots_r.workspace().unwrap();
        assert_eq!(
            sp_r.eval_jet_with_workspace(0.5, 2, Side::Right, &mut ws_same_deg_r),
            Err(LieError::InvalidKnotVector)
        );
        let same_deg_diff_knots_t =
            SE3Spline::uniform_open(3, sp_t.control_poses().to_vec(), 0.25, 0.0).unwrap();
        let mut ws_same_deg_t = same_deg_diff_knots_t.workspace().unwrap();
        assert_eq!(
            sp_t.eval_jet_with_workspace(0.5, 2, Side::Right, &mut ws_same_deg_t),
            Err(LieError::InvalidKnotVector)
        );

        let sentinel_r = SO3Jet {
            pose: SO3::exp(&[0.9, -0.4, 0.2]).unwrap(),
            vel: [1.0, 2.0, 3.0],
            acc: [4.0, 5.0, 6.0],
            jerk: [7.0, 8.0, 9.0],
        };
        let mut out_atomic_r = [sentinel_r; 4];
        assert!(matches!(
            sp_r.eval_jets_batch_with_workspace_into(
                &[0.1, 0.3, 0.5, 1.5],
                3,
                &mut out_atomic_r,
                &mut ws_r
            ),
            Err(LieError::ParameterOutOfRange { .. })
        ));
        assert_eq!(out_atomic_r, [sentinel_r; 4]);

        let sentinel_t = SE3Jet {
            pose: SE3::exp(&[1.0, -2.0, 3.0, 0.2, -0.3, 0.4]).unwrap(),
            vel: [1.0; 6],
            acc: [2.0; 6],
            jerk: [3.0; 6],
        };
        let mut out_atomic_t = [sentinel_t; 4];
        assert!(matches!(
            sp_t.eval_jets_batch_with_workspace_into(
                &[0.1, 0.3, 0.5, f64::NAN],
                3,
                &mut out_atomic_t,
                &mut ws_t
            ),
            Err(LieError::ParameterOutOfRange { .. })
        ));
        assert_eq!(out_atomic_t, [sentinel_t; 4]);

        let mut big_params: Vec<f64> = (0..300).map(|i| i as f64 / 299.0).collect();
        big_params[295] = 1.5;
        let mut big_out_r = vec![sentinel_r; 300];
        assert!(matches!(
            sp_r.eval_jets_batch_into(&big_params, 3, &mut big_out_r),
            Err(LieError::ParameterOutOfRange { .. })
        ));
        assert!(big_out_r.iter().all(|j| *j == sentinel_r));

        let mut big_out_t = vec![sentinel_t; 300];
        assert!(matches!(
            sp_t.eval_jets_batch_into(&big_params, 3, &mut big_out_t),
            Err(LieError::ParameterOutOfRange { .. })
        ));
        assert!(big_out_t.iter().all(|j| *j == sentinel_t));
    });

    assert!(
        result.is_ok(),
        "unexpected panic during adversarial spline torture"
    );
}

#[cfg(feature = "diff")]
#[test]
fn adversarial_diff_zero_panic_and_clean_errors() {
    let result = catch_unwind(|| {
        let r_poses = vec![
            SO3::identity(),
            SO3::exp(&[0.2, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.3, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.0, 0.4]).unwrap(),
            SO3::exp(&[-0.2, 0.2, 0.1]).unwrap(),
        ];
        let t_poses: Vec<SE3> = r_poses
            .iter()
            .enumerate()
            .map(|(i, &r)| SE3::from_rot_trans(r, [i as f64, -0.5 * i as f64, 0.2]).unwrap())
            .collect();

        let sp_r = SO3Spline::uniform_clamped(3, r_poses.clone()).unwrap();
        let sp_t = SE3Spline::uniform_clamped(3, t_poses.clone()).unwrap();
        let other_r = SO3Spline::uniform_open(3, r_poses, 0.25, 0.0).unwrap();
        let other_t = SE3Spline::uniform_open(3, t_poses, 0.25, 0.0).unwrap();

        let mut ws_r = sp_r.diff_workspace().unwrap();
        let mut ws_t = sp_t.diff_workspace().unwrap();
        let mut ws_other_r = other_r.diff_workspace().unwrap();
        let mut ws_other_t = other_t.diff_workspace().unwrap();

        let ok_d_r = vec![[0.1, -0.2, 0.3]; sp_r.num_control_poses()];
        let ok_d_t = vec![[0.1, -0.2, 0.3, 0.05, -0.04, 0.03]; sp_t.num_control_poses()];
        let ok_cot_r = SO3JetCotangent {
            pose: [1.0, 0.0, 0.0],
            vel: [0.0, 1.0, 0.0],
            acc: [0.0, 0.0, 1.0],
            jerk: [1.0, 1.0, 1.0],
        };
        let ok_cot_t = SE3JetCotangent {
            pose: [1.0; 6],
            vel: [0.5; 6],
            acc: [-0.5; 6],
            jerk: [0.25; 6],
        };

        let mut bar_r = [[7.0; 3]; 4];
        let mut bar_t = [[7.0; 6]; 4];
        let mut jac_r = [[[7.0; 3]; 3]; 4];
        let mut jac_t = [[[7.0; 6]; 6]; 4];

        for bad_u in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
            assert!(matches!(
                sp_r.jvp_jet(bad_u, 3, &ok_d_r, 1.0),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_t.jvp_jet(bad_u, 3, &ok_d_t, 1.0),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_r.vjp_jet(bad_u, 3, &ok_cot_r),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_t.vjp_jet(bad_u, 3, &ok_cot_t),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_r.pose_jacobian_csr(&[bad_u]),
                Err(LieError::ParameterOutOfRange { .. })
            ));
            assert!(matches!(
                sp_t.jet_jacobian_csr(&[bad_u], 2),
                Err(LieError::ParameterOutOfRange { .. })
            ));
        }

        for bad_s in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                sp_r.jvp_jet(0.5, 3, &ok_d_r, bad_s),
                Err(LieError::NonFiniteInput)
            );
            assert_eq!(
                sp_t.jvp_jet(0.5, 3, &ok_d_t, bad_s),
                Err(LieError::NonFiniteInput)
            );
            let mut bad_d_r = ok_d_r.clone();
            bad_d_r[0][1] = bad_s;
            assert_eq!(
                sp_r.jvp_jet_with_workspace(0.5, 3, Side::Right, &bad_d_r, 0.0, &mut ws_r),
                Err(LieError::NonFiniteInput)
            );
            let mut bad_d_t = ok_d_t.clone();
            bad_d_t[4][5] = bad_s;
            assert_eq!(
                sp_t.jvp_jet_with_workspace(0.5, 3, Side::Right, &bad_d_t, 0.0, &mut ws_t),
                Err(LieError::NonFiniteInput)
            );
            let mut bad_cot_r = ok_cot_r;
            bad_cot_r.jerk[2] = bad_s;
            assert_eq!(
                sp_r.vjp_jet_active_with_workspace_into(
                    0.5,
                    1,
                    Side::Right,
                    &bad_cot_r,
                    &mut bar_r,
                    &mut ws_r
                ),
                Err(LieError::NonFiniteInput)
            );
            let mut bad_cot_t = ok_cot_t;
            bad_cot_t.acc[3] = bad_s;
            assert_eq!(
                sp_t.vjp_jet_active_with_workspace_into(
                    0.5,
                    1,
                    Side::Right,
                    &bad_cot_t,
                    &mut bar_t,
                    &mut ws_t
                ),
                Err(LieError::NonFiniteInput)
            );
        }
        assert_eq!(bar_r, [[7.0; 3]; 4]);
        assert_eq!(bar_t, [[7.0; 6]; 4]);

        assert!(matches!(
            sp_r.jvp_jet(0.5, 4, &ok_d_r, 0.0),
            Err(LieError::Basis(BasisError::InvalidDerivativeOrder { .. }))
        ));
        assert!(matches!(
            sp_t.jet_jacobians_active_with_workspace_into(
                0.5,
                4,
                Side::Right,
                &mut jac_t,
                &mut ws_t
            ),
            Err(LieError::Basis(BasisError::InvalidDerivativeOrder { .. }))
        ));
        assert!(matches!(
            sp_r.jet_jacobian_csr(&[0.5], 4),
            Err(LieError::Basis(BasisError::InvalidDerivativeOrder { .. }))
        ));

        assert_eq!(
            sp_r.jvp_jet(0.5, 3, &ok_d_r[..3], 0.0),
            Err(LieError::DimensionMismatch {
                expected: 5,
                actual: 3
            })
        );
        assert_eq!(
            sp_t.jvp_jet(0.5, 3, &ok_d_t[..2], 0.0),
            Err(LieError::DimensionMismatch {
                expected: 5,
                actual: 2
            })
        );

        let mut tiny_bar_r = [[0.0; 3]; 3];
        assert_eq!(
            sp_r.vjp_jet_active_with_workspace_into(
                0.5,
                3,
                Side::Right,
                &ok_cot_r,
                &mut tiny_bar_r,
                &mut ws_r
            ),
            Err(LieError::OutputBufferTooSmall {
                required: 4,
                actual: 3
            })
        );
        let mut tiny_jac_t = [[[0.0; 6]; 6]; 2];
        assert_eq!(
            sp_t.pose_jacobian_active_with_workspace_into(
                0.5,
                Side::Right,
                &mut tiny_jac_t,
                &mut ws_t
            ),
            Err(LieError::OutputBufferTooSmall {
                required: 4,
                actual: 2
            })
        );

        let mut b_ctrl_r = vec![[9.0; 3]; 5];
        let mut b_u_r = vec![9.0; 2];
        assert_eq!(
            sp_r.vjp_jets_batch_into(&[0.2, 0.5], 3, &[ok_cot_r], &mut b_ctrl_r, &mut b_u_r),
            Err(LieError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            sp_r.vjp_jets_batch_into(
                &[0.2, 0.5],
                3,
                &[ok_cot_r, ok_cot_r],
                &mut b_ctrl_r[..4],
                &mut b_u_r
            ),
            Err(LieError::OutputBufferTooSmall {
                required: 5,
                actual: 4
            })
        );
        assert_eq!(
            sp_r.vjp_jets_batch_into(
                &[0.2, 0.5],
                3,
                &[ok_cot_r, ok_cot_r],
                &mut b_ctrl_r,
                &mut b_u_r[..1]
            ),
            Err(LieError::OutputBufferTooSmall {
                required: 2,
                actual: 1
            })
        );
        assert_eq!(b_ctrl_r, vec![[9.0; 3]; 5]);
        assert_eq!(b_u_r, vec![9.0; 2]);

        assert_eq!(
            sp_r.jvp_jet_with_workspace(0.5, 2, Side::Right, &ok_d_r, 0.0, &mut ws_other_r),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            sp_t.pose_jacobian_active_with_workspace_into(
                0.5,
                Side::Right,
                &mut jac_t,
                &mut ws_other_t
            ),
            Err(LieError::InvalidKnotVector)
        );
        assert_eq!(
            sp_r.vjp_jets_batch_with_workspace_into(
                &[0.2, 0.5],
                2,
                &[ok_cot_r, ok_cot_r],
                &mut b_ctrl_r,
                &mut b_u_r,
                &mut ws_other_r
            ),
            Err(LieError::InvalidKnotVector)
        );

        let noncommuting_r = vec![
            SO3::identity(),
            SO3::exp(&[2.4, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, 2.4, 0.0]).unwrap(),
            SO3::exp(&[0.0, 0.0, 2.4]).unwrap(),
            SO3::exp(&[-2.4, 0.0, 0.0]).unwrap(),
            SO3::exp(&[0.0, -2.4, 0.0]).unwrap(),
        ];
        let sp_r_ov = SO3Spline::uniform_open(3, noncommuting_r, 3e-103, 0.0).unwrap();
        let mut ws_r_ov = sp_r_ov.diff_workspace().unwrap();
        let d_ov_r = vec![[1.0, 0.5, -0.5]; 6];
        assert_eq!(
            sp_r_ov.jvp_jet_with_workspace(1.5e-103, 3, Side::Right, &d_ov_r, 1.0, &mut ws_r_ov),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(
            sp_r_ov.vjp_jet_active_with_workspace_into(
                1.5e-103,
                3,
                Side::Right,
                &ok_cot_r,
                &mut bar_r,
                &mut ws_r_ov
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(bar_r, [[7.0; 3]; 4]);
        assert_eq!(
            sp_r_ov.jet_jacobians_active_with_workspace_into(
                1.5e-103,
                3,
                Side::Right,
                &mut jac_r,
                &mut ws_r_ov
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(jac_r, [[[7.0; 3]; 3]; 4]);

        let mut ov_batch_ctrl_r = vec![[11.0; 3]; 6];
        let mut ov_batch_u_r = vec![11.0; 2];
        assert_eq!(
            sp_r_ov.vjp_jets_batch_with_workspace_into(
                &[0.5e-103, 1.5e-103],
                3,
                &[ok_cot_r, ok_cot_r],
                &mut ov_batch_ctrl_r,
                &mut ov_batch_u_r,
                &mut ws_r_ov
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(ov_batch_ctrl_r, vec![[11.0; 3]; 6]);
        assert_eq!(ov_batch_u_r, vec![11.0; 2]);
        assert_eq!(
            sp_r_ov.vjp_jets_batch_into(
                &[0.5e-103, 1.5e-103],
                3,
                &[ok_cot_r, ok_cot_r],
                &mut ov_batch_ctrl_r,
                &mut ov_batch_u_r
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(ov_batch_ctrl_r, vec![[11.0; 3]; 6]);
        assert_eq!(ov_batch_u_r, vec![11.0; 2]);

        let poses_1e250 = vec![
            SE3::from_rot_trans(SO3::identity(), [0.0, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.5, 0.0, 0.0]).unwrap(), [1e250, 0.0, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.0, 0.6, 0.0]).unwrap(), [0.0, 1e250, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.0, 0.0, 0.7]).unwrap(), [0.0, 0.0, 1e250]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[0.4, -0.5, 0.2]).unwrap(), [1e250, 1e250, 0.0]).unwrap(),
            SE3::from_rot_trans(SO3::exp(&[-0.3, 0.4, 0.6]).unwrap(), [0.0, 1e250, 1e250]).unwrap(),
        ];
        let sp_t_ov = SE3Spline::uniform_open(3, poses_1e250, 1e-25, 0.0).unwrap();
        let mut ws_t_ov = sp_t_ov.diff_workspace().unwrap();
        assert_eq!(
            sp_t_ov.vjp_jet_active_with_workspace_into(
                0.5e-25,
                3,
                Side::Right,
                &ok_cot_t,
                &mut bar_t,
                &mut ws_t_ov
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(bar_t, [[7.0; 6]; 4]);
        assert_eq!(
            sp_t_ov.jet_jacobians_active_with_workspace_into(
                0.5e-25,
                3,
                Side::Right,
                &mut jac_t,
                &mut ws_t_ov
            ),
            Err(LieError::Basis(BasisError::NumericalOverflow))
        );
        assert_eq!(jac_t, [[[7.0; 6]; 6]; 4]);

        for &batch_len in &[256usize, 257, 320] {
            let batch_params: Vec<f64> = (0..batch_len)
                .map(|i| (i as f64 + 0.5) / (batch_len as f64))
                .collect();

            let mut cots_r = vec![ok_cot_r; batch_len];
            cots_r[batch_len - 1].vel[0] = f64::MAX;
            let mut sentinel_ctrl_r = vec![[91.0; 3]; sp_r.num_control_poses()];
            let mut sentinel_u_r = vec![91.0; batch_len];
            assert_eq!(
                sp_r.vjp_jets_batch_with_workspace_into(
                    &batch_params,
                    3,
                    &cots_r,
                    &mut sentinel_ctrl_r,
                    &mut sentinel_u_r,
                    &mut ws_r
                ),
                Err(LieError::Basis(BasisError::NumericalOverflow))
            );
            assert!(sentinel_ctrl_r.iter().all(|v| *v == [91.0; 3]));
            assert!(sentinel_u_r.iter().all(|&v| v == 91.0));
            assert_eq!(
                sp_r.vjp_jets_batch_into(
                    &batch_params,
                    3,
                    &cots_r,
                    &mut sentinel_ctrl_r,
                    &mut sentinel_u_r
                ),
                Err(LieError::Basis(BasisError::NumericalOverflow))
            );
            assert!(sentinel_ctrl_r.iter().all(|v| *v == [91.0; 3]));
            assert!(sentinel_u_r.iter().all(|&v| v == 91.0));

            let mut cots_t = vec![ok_cot_t; batch_len];
            cots_t[batch_len - 1].vel[0] = f64::MAX;
            let mut sentinel_ctrl_t = vec![[91.0; 6]; sp_t.num_control_poses()];
            let mut sentinel_u_t = vec![91.0; batch_len];
            assert_eq!(
                sp_t.vjp_jets_batch_with_workspace_into(
                    &batch_params,
                    3,
                    &cots_t,
                    &mut sentinel_ctrl_t,
                    &mut sentinel_u_t,
                    &mut ws_t
                ),
                Err(LieError::Basis(BasisError::NumericalOverflow))
            );
            assert!(sentinel_ctrl_t.iter().all(|v| *v == [91.0; 6]));
            assert!(sentinel_u_t.iter().all(|&v| v == 91.0));
            assert_eq!(
                sp_t.vjp_jets_batch_into(
                    &batch_params,
                    3,
                    &cots_t,
                    &mut sentinel_ctrl_t,
                    &mut sentinel_u_t
                ),
                Err(LieError::Basis(BasisError::NumericalOverflow))
            );
            assert!(sentinel_ctrl_t.iter().all(|v| *v == [91.0; 6]));
            assert!(sentinel_u_t.iter().all(|&v| v == 91.0));
        }

        #[cfg(feature = "linalg")]
        {
            let dup_csr = CsrMatrix {
                data: vec![1.0, 2.0],
                indices: vec![0, 0],
                indptr: vec![0, 2],
                nrows: 1,
                ncols: 2,
            };
            assert!(matches!(
                csr_to_faer_csc(&dup_csr),
                Err(LieError::Basis(BasisError::InvalidRange { .. }))
            ));

            for &huge_ncols in &[
                isize::MAX as usize,
                (isize::MAX as usize) / std::mem::size_of::<usize>() + 1,
            ] {
                let huge_empty_csr = CsrMatrix {
                    data: Vec::new(),
                    indices: Vec::new(),
                    indptr: vec![0],
                    nrows: 0,
                    ncols: huge_ncols,
                };
                assert!(matches!(
                    csr_to_faer_csc(&huge_empty_csr),
                    Err(LieError::Basis(BasisError::NumericalOverflow))
                ));
            }
        }
    });

    assert!(
        result.is_ok(),
        "unexpected panic during adversarial diff torture"
    );
}
