use std::fs;
use std::path::Path;

#[cfg(all(feature = "diff", feature = "linalg"))]
use lieflow_core::{csr_to_faer_csc, FitOptions, FitResult};
use lieflow_core::{
    BasisError, LieError, SE3Jet, SE3Spline, SO3Jet, SO3Spline, Side, SplineWorkspace, SE3, SO3,
};
#[cfg(feature = "diff")]
use lieflow_core::{
    CsrMatrix, DiffWorkspace, SE3JetCotangent, SE3JetTangent, SO3JetCotangent, SO3JetTangent,
};

type Mat3 = [[f64; 3]; 3];
type Mat4 = [[f64; 4]; 4];
type Mat6 = [[f64; 6]; 6];
type Mat3x6 = [[f64; 6]; 3];
type Vec3Triple = ([f64; 3], [f64; 3], [f64; 3]);
type Vec6Triple = ([f64; 6], [f64; 6], [f64; 6]);
type LieResult = Result<(), LieError>;

#[test]
fn public_api_exports_match_snapshot() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib_src = fs::read_to_string(manifest_dir.join("src/lib.rs")).unwrap();
    let expected = fs::read_to_string(manifest_dir.join("api_snapshot.txt")).unwrap();

    let mut actual_exports: Vec<&str> = lib_src
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("pub ") && !line.starts_with("pub("))
        .collect();
    actual_exports.sort_unstable();

    for line in &actual_exports {
        assert!(
            !line.starts_with("pub mod "),
            "unexpected pub mod export in lib.rs: {line}"
        );
    }

    let mut expected_exports: Vec<&str> = expected
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    expected_exports.sort_unstable();

    assert_eq!(actual_exports, expected_exports);
}

#[test]
fn public_method_signatures_are_stable() {
    use lieflow_core::{SplitSE3Spline, TwistFrame};
    let _: fn(SO3Jet, TwistFrame, usize) -> Result<SO3Jet, LieError> = SO3Jet::in_frame;
    let _: fn(SE3Jet, TwistFrame, usize) -> Result<SE3Jet, LieError> = SE3Jet::in_frame;
    type SplitFrameEval = fn(
        &SplitSE3Spline,
        f64,
        usize,
        Side,
        TwistFrame,
        &mut SplineWorkspace<'_>,
    ) -> Result<SE3Jet, LieError>;
    let _: SplitFrameEval = SplitSE3Spline::eval_jet_with_workspace_in_frame;
    let _: fn() -> SO3 = SO3::identity;
    let _: fn(f64, f64, f64, f64) -> Result<SO3, LieError> = SO3::from_quaternion;
    let _: fn(&Mat3) -> Result<SO3, LieError> = SO3::from_matrix;
    let _: fn(&SO3) -> Mat3 = SO3::to_matrix;
    let _: fn(&SO3) -> [f64; 4] = SO3::quaternion;
    let _: fn(&SO3, &SO3) -> SO3 = SO3::compose;
    let _: fn(&SO3) -> SO3 = SO3::inverse;
    let _: fn(&SO3, &[f64; 3]) -> [f64; 3] = SO3::act;
    let _: fn(&[f64; 3]) -> Mat3 = SO3::hat;
    let _: fn(&Mat3) -> [f64; 3] = SO3::vee;
    let _: fn(&[f64; 3]) -> Result<SO3, LieError> = SO3::exp;
    let _: fn(&SO3) -> [f64; 3] = SO3::log;
    let _: fn(&SO3) -> Mat3 = SO3::adjoint;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::left_jacobian;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::right_jacobian;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::left_jacobian_inv;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::right_jacobian_inv;
    let _: fn(&SO3, &[f64; 3]) -> Result<SO3, LieError> = SO3::rplus;
    let _: fn(&SO3, &SO3) -> [f64; 3] = SO3::rminus;
    let _: fn(&[f64; 3], &SO3) -> Result<SO3, LieError> = SO3::lplus;
    let _: fn(&SO3, &SO3) -> [f64; 3] = SO3::lminus;
    let _: fn(&SO3, &SO3) -> Mat3 = SO3::jacobian_compose_lhs;
    let _: fn() -> Mat3 = SO3::jacobian_compose_rhs;
    let _: fn(&SO3) -> Mat3 = SO3::jacobian_inverse;
    let _: fn(&SO3, &[f64; 3]) -> Mat3 = SO3::jacobian_act_rot;
    let _: fn(&SO3) -> Mat3 = SO3::jacobian_act_point;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::jacobian_rplus_lhs;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::jacobian_rplus_rhs;
    let _: fn(&SO3, &SO3) -> Result<Mat3, LieError> = SO3::jacobian_rminus_lhs;
    let _: fn(&SO3, &SO3) -> Result<Mat3, LieError> = SO3::jacobian_rminus_rhs;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::jacobian_lplus_lhs;
    let _: fn(&[f64; 3]) -> Result<Mat3, LieError> = SO3::jacobian_lplus_rhs;
    let _: fn(&SO3, &SO3) -> Result<Mat3, LieError> = SO3::jacobian_lminus_lhs;
    let _: fn(&SO3, &SO3) -> Result<Mat3, LieError> = SO3::jacobian_lminus_rhs;
    let _: fn(&[f64; 3], &[f64; 3]) -> [f64; 3] = SO3::lie_bracket;
    let _: fn(&[f64; 3], &[f64; 3]) -> [f64; 3] = SO3::lie_bracket_transpose;
    let _: fn(&SO3, &[f64; 3]) -> [f64; 3] = SO3::adjoint_inv_transpose_apply;

    let _: fn() -> SE3 = SE3::identity;
    let _: fn(SO3, [f64; 3]) -> Result<SE3, LieError> = SE3::from_rot_trans;
    let _: fn(&Mat4) -> Result<SE3, LieError> = SE3::from_matrix;
    let _: fn(&SE3) -> Mat4 = SE3::to_matrix;
    let _: fn(&SE3) -> SO3 = SE3::rotation;
    let _: fn(&SE3) -> [f64; 3] = SE3::translation;
    let _: fn(&SE3, &SE3) -> SE3 = SE3::compose;
    let _: fn(&SE3) -> SE3 = SE3::inverse;
    let _: fn(&SE3, &[f64; 3]) -> [f64; 3] = SE3::act;
    let _: fn(&[f64; 6]) -> Mat4 = SE3::hat;
    let _: fn(&Mat4) -> [f64; 6] = SE3::vee;
    let _: fn(&[f64; 6]) -> Result<SE3, LieError> = SE3::exp;
    let _: fn(&SE3) -> Result<[f64; 6], LieError> = SE3::log;
    let _: fn(&SE3) -> Mat6 = SE3::adjoint;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::left_jacobian;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::right_jacobian;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::left_jacobian_inv;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::right_jacobian_inv;
    let _: fn(&SE3, &[f64; 6]) -> Result<SE3, LieError> = SE3::rplus;
    let _: fn(&SE3, &SE3) -> Result<[f64; 6], LieError> = SE3::rminus;
    let _: fn(&[f64; 6], &SE3) -> Result<SE3, LieError> = SE3::lplus;
    let _: fn(&SE3, &SE3) -> Result<[f64; 6], LieError> = SE3::lminus;
    let _: fn(&SE3, &SE3) -> Mat6 = SE3::jacobian_compose_lhs;
    let _: fn() -> Mat6 = SE3::jacobian_compose_rhs;
    let _: fn(&SE3) -> Mat6 = SE3::jacobian_inverse;
    let _: fn(&SE3, &[f64; 3]) -> Mat3x6 = SE3::jacobian_act_transform;
    let _: fn(&SE3) -> Mat3 = SE3::jacobian_act_point;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::jacobian_rplus_lhs;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::jacobian_rplus_rhs;
    let _: fn(&SE3, &SE3) -> Result<Mat6, LieError> = SE3::jacobian_rminus_lhs;
    let _: fn(&SE3, &SE3) -> Result<Mat6, LieError> = SE3::jacobian_rminus_rhs;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::jacobian_lplus_lhs;
    let _: fn(&[f64; 6]) -> Result<Mat6, LieError> = SE3::jacobian_lplus_rhs;
    let _: fn(&SE3, &SE3) -> Result<Mat6, LieError> = SE3::jacobian_lminus_lhs;
    let _: fn(&SE3, &SE3) -> Result<Mat6, LieError> = SE3::jacobian_lminus_rhs;
    let _: fn(&[f64; 6], &[f64; 6]) -> [f64; 6] = SE3::lie_bracket;
    let _: fn(&[f64; 6], &[f64; 6]) -> [f64; 6] = SE3::lie_bracket_transpose;
    let _: fn(&SE3, &[f64; 6]) -> [f64; 6] = SE3::adjoint_inv_transpose_apply;

    let _: fn(BasisError) -> LieError = LieError::from;

    fn assert_workspace_signatures<'a>(_marker: &'a [f64]) {
        let _: fn(&'a [f64], usize) -> Result<SplineWorkspace<'a>, LieError> =
            SplineWorkspace::<'a>::new;
        let _: fn(&SplineWorkspace<'a>) -> usize = SplineWorkspace::<'a>::degree;
        let _: fn(&SplineWorkspace<'a>) -> &'a [f64] = SplineWorkspace::<'a>::knots;
    }
    assert_workspace_signatures(&[]);

    let _: fn(&SO3Jet) -> [f64; 3] = SO3Jet::spatial_vel;
    let _: fn(&SO3Jet) -> [f64; 3] = SO3Jet::spatial_acc;
    let _: fn(&SO3Jet) -> [f64; 3] = SO3Jet::spatial_jerk;
    let _: fn(&SO3Jet, f64, f64, f64) -> Vec3Triple = SO3Jet::time_derivatives;

    let _: fn(usize, Vec<f64>, Vec<SO3>) -> Result<SO3Spline, LieError> = SO3Spline::new;
    let _: fn(usize, Vec<SO3>) -> Result<SO3Spline, LieError> = SO3Spline::uniform_clamped;
    let _: fn(usize, Vec<SO3>, f64, f64) -> Result<SO3Spline, LieError> = SO3Spline::uniform_open;
    let _: fn(&SO3Spline) -> usize = SO3Spline::degree;
    let _: fn(&SO3Spline) -> &[f64] = SO3Spline::knots;
    let _: fn(&SO3Spline) -> &[SO3] = SO3Spline::control_poses;
    let _: fn(&SO3Spline) -> &[[f64; 3]] = SO3Spline::relative_twists;
    let _: fn(&SO3Spline) -> (f64, f64) = SO3Spline::domain;
    let _: fn(&SO3Spline) -> usize = SO3Spline::num_control_poses;
    let _: fn(&SO3Spline) -> Result<SplineWorkspace<'_>, LieError> = SO3Spline::workspace;
    let _: fn(&SO3Spline, f64) -> Result<SO3, LieError> = SO3Spline::eval;
    let _: fn(&SO3Spline, f64, &mut SplineWorkspace<'_>) -> Result<SO3, LieError> =
        SO3Spline::eval_with_workspace;
    let _: fn(&SO3Spline, f64, usize) -> Result<SO3Jet, LieError> = SO3Spline::eval_jet;
    let _: fn(&SO3Spline, f64, usize, Side, &mut SplineWorkspace<'_>) -> Result<SO3Jet, LieError> =
        SO3Spline::eval_jet_with_workspace;
    let _: fn(&SO3Spline, &[f64], &mut [SO3]) -> LieResult = SO3Spline::eval_batch_into;
    let _: fn(&SO3Spline, &[f64], usize, &mut [SO3Jet]) -> LieResult =
        SO3Spline::eval_jets_batch_into;
    let _: fn(&SO3Spline, &[f64], usize, &mut [SO3Jet], &mut SplineWorkspace<'_>) -> LieResult =
        SO3Spline::eval_jets_batch_with_workspace_into;

    let _: fn(&SE3Jet) -> [f64; 6] = SE3Jet::spatial_vel;
    let _: fn(&SE3Jet) -> [f64; 6] = SE3Jet::spatial_acc;
    let _: fn(&SE3Jet) -> [f64; 6] = SE3Jet::spatial_jerk;
    let _: fn(&SE3Jet, f64, f64, f64) -> Vec6Triple = SE3Jet::time_derivatives;

    let _: fn(usize, Vec<f64>, Vec<SE3>) -> Result<SE3Spline, LieError> = SE3Spline::new;
    let _: fn(usize, Vec<SE3>) -> Result<SE3Spline, LieError> = SE3Spline::uniform_clamped;
    let _: fn(usize, Vec<SE3>, f64, f64) -> Result<SE3Spline, LieError> = SE3Spline::uniform_open;
    let _: fn(&SE3Spline) -> usize = SE3Spline::degree;
    let _: fn(&SE3Spline) -> &[f64] = SE3Spline::knots;
    let _: fn(&SE3Spline) -> &[SE3] = SE3Spline::control_poses;
    let _: fn(&SE3Spline) -> &[[f64; 6]] = SE3Spline::relative_twists;
    let _: fn(&SE3Spline) -> (f64, f64) = SE3Spline::domain;
    let _: fn(&SE3Spline) -> usize = SE3Spline::num_control_poses;
    let _: fn(&SE3Spline) -> Result<SplineWorkspace<'_>, LieError> = SE3Spline::workspace;
    let _: fn(&SE3Spline, f64) -> Result<SE3, LieError> = SE3Spline::eval;
    let _: fn(&SE3Spline, f64, &mut SplineWorkspace<'_>) -> Result<SE3, LieError> =
        SE3Spline::eval_with_workspace;
    let _: fn(&SE3Spline, f64, usize) -> Result<SE3Jet, LieError> = SE3Spline::eval_jet;
    let _: fn(&SE3Spline, f64, usize, Side, &mut SplineWorkspace<'_>) -> Result<SE3Jet, LieError> =
        SE3Spline::eval_jet_with_workspace;
    let _: fn(&SE3Spline, &[f64], &mut [SE3]) -> LieResult = SE3Spline::eval_batch_into;
    let _: fn(&SE3Spline, &[f64], usize, &mut [SE3Jet]) -> LieResult =
        SE3Spline::eval_jets_batch_into;
    let _: fn(&SE3Spline, &[f64], usize, &mut [SE3Jet], &mut SplineWorkspace<'_>) -> LieResult =
        SE3Spline::eval_jets_batch_with_workspace_into;

    #[cfg(feature = "diff")]
    {
        type Vec3 = [f64; 3];
        type Vec6 = [f64; 6];
        type SO3JvpOut = Result<(SO3Jet, SO3JetTangent), LieError>;
        type SE3JvpOut = Result<(SE3Jet, SE3JetTangent), LieError>;
        type SO3VjpOut = Result<(SO3Jet, Vec<Vec3>, f64), LieError>;
        type SE3VjpOut = Result<(SE3Jet, Vec<Vec6>, f64), LieError>;
        type SO3VjpActOut = Result<(SO3Jet, usize, f64), LieError>;
        type SE3VjpActOut = Result<(SE3Jet, usize, f64), LieError>;
        type SO3PoseJacOut = Result<(SO3, usize, Vec3), LieError>;
        type SO3JetJacOut = Result<(SO3Jet, usize, Vec3), LieError>;
        type SE3PoseJacOut = Result<(SE3, usize, Vec6), LieError>;
        type SE3JetJacOut = Result<(SE3Jet, usize, Vec6), LieError>;
        type SO3VjpBatchFn =
            fn(&SO3Spline, &[f64], usize, &[SO3JetCotangent], &mut [Vec3], &mut [f64]) -> LieResult;
        type SO3VjpBatchWsFn = fn(
            &SO3Spline,
            &[f64],
            usize,
            &[SO3JetCotangent],
            &mut [Vec3],
            &mut [f64],
            &mut DiffWorkspace<'_>,
        ) -> LieResult;
        type SE3VjpBatchFn =
            fn(&SE3Spline, &[f64], usize, &[SE3JetCotangent], &mut [Vec6], &mut [f64]) -> LieResult;
        type SE3VjpBatchWsFn = fn(
            &SE3Spline,
            &[f64],
            usize,
            &[SE3JetCotangent],
            &mut [Vec6],
            &mut [f64],
            &mut DiffWorkspace<'_>,
        ) -> LieResult;

        fn assert_diff_workspace_signatures<'a>(_marker: &'a [f64]) {
            let _: fn(&'a [f64], usize) -> Result<DiffWorkspace<'a>, LieError> =
                DiffWorkspace::<'a>::new;
            let _: fn(&DiffWorkspace<'a>) -> usize = DiffWorkspace::<'a>::degree;
            let _: fn(&DiffWorkspace<'a>) -> &'a [f64] = DiffWorkspace::<'a>::knots;
        }
        assert_diff_workspace_signatures(&[]);

        let _: fn(&SO3Spline) -> Result<DiffWorkspace<'_>, LieError> = SO3Spline::diff_workspace;
        let _: fn(&SO3Spline, f64, usize, &[Vec3], f64) -> SO3JvpOut = SO3Spline::jvp_jet;
        let _: fn(&SO3Spline, f64, usize, Side, &[Vec3], f64, &mut DiffWorkspace<'_>) -> SO3JvpOut =
            SO3Spline::jvp_jet_with_workspace;
        let _: fn(&SO3Spline, f64, usize, &SO3JetCotangent) -> SO3VjpOut = SO3Spline::vjp_jet;
        let _: fn(
            &SO3Spline,
            f64,
            usize,
            Side,
            &SO3JetCotangent,
            &mut [Vec3],
            &mut DiffWorkspace<'_>,
        ) -> SO3VjpActOut = SO3Spline::vjp_jet_active_with_workspace_into;
        let _: SO3VjpBatchFn = SO3Spline::vjp_jets_batch_into;
        let _: SO3VjpBatchWsFn = SO3Spline::vjp_jets_batch_with_workspace_into;
        let _: fn(&SO3Spline, f64, Side, &mut [Mat3], &mut DiffWorkspace<'_>) -> SO3PoseJacOut =
            SO3Spline::pose_jacobian_active_with_workspace_into;
        let _: fn(
            &SO3Spline,
            f64,
            usize,
            Side,
            &mut [Mat3],
            &mut DiffWorkspace<'_>,
        ) -> SO3JetJacOut = SO3Spline::jet_jacobians_active_with_workspace_into;
        let _: fn(&SO3Spline, &[f64]) -> Result<CsrMatrix, LieError> = SO3Spline::pose_jacobian_csr;
        let _: fn(&SO3Spline, &[f64], usize) -> Result<CsrMatrix, LieError> =
            SO3Spline::jet_jacobian_csr;

        let _: fn(&SE3Spline) -> Result<DiffWorkspace<'_>, LieError> = SE3Spline::diff_workspace;
        let _: fn(&SE3Spline, f64, usize, &[Vec6], f64) -> SE3JvpOut = SE3Spline::jvp_jet;
        let _: fn(&SE3Spline, f64, usize, Side, &[Vec6], f64, &mut DiffWorkspace<'_>) -> SE3JvpOut =
            SE3Spline::jvp_jet_with_workspace;
        let _: fn(&SE3Spline, f64, usize, &SE3JetCotangent) -> SE3VjpOut = SE3Spline::vjp_jet;
        let _: fn(
            &SE3Spline,
            f64,
            usize,
            Side,
            &SE3JetCotangent,
            &mut [Vec6],
            &mut DiffWorkspace<'_>,
        ) -> SE3VjpActOut = SE3Spline::vjp_jet_active_with_workspace_into;
        let _: SE3VjpBatchFn = SE3Spline::vjp_jets_batch_into;
        let _: SE3VjpBatchWsFn = SE3Spline::vjp_jets_batch_with_workspace_into;
        let _: fn(&SE3Spline, f64, Side, &mut [Mat6], &mut DiffWorkspace<'_>) -> SE3PoseJacOut =
            SE3Spline::pose_jacobian_active_with_workspace_into;
        let _: fn(
            &SE3Spline,
            f64,
            usize,
            Side,
            &mut [Mat6],
            &mut DiffWorkspace<'_>,
        ) -> SE3JetJacOut = SE3Spline::jet_jacobians_active_with_workspace_into;
        let _: fn(&SE3Spline, &[f64]) -> Result<CsrMatrix, LieError> = SE3Spline::pose_jacobian_csr;
        let _: fn(&SE3Spline, &[f64], usize) -> Result<CsrMatrix, LieError> =
            SE3Spline::jet_jacobian_csr;
    }

    #[cfg(all(feature = "diff", feature = "linalg"))]
    {
        type SO3FitFn = fn(
            usize,
            Vec<f64>,
            &[f64],
            &[SO3],
            Option<&[SO3]>,
            Option<&[f64]>,
            FitOptions,
        ) -> Result<FitResult<SO3Spline>, LieError>;
        type SE3FitFn = fn(
            usize,
            Vec<f64>,
            &[f64],
            &[SE3],
            Option<&[SE3]>,
            Option<&[f64]>,
            FitOptions,
        ) -> Result<FitResult<SE3Spline>, LieError>;

        let _ = csr_to_faer_csc;
        let _opts: FitOptions = FitOptions::default();
        let _: SO3FitFn = SO3Spline::fit_lsq;
        let _: SE3FitFn = SE3Spline::fit_lsq;
    }
}
