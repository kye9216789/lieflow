use std::fs;
use std::path::Path;

use lieflow_core::{LieError, SE3, SO3};

type Mat3 = [[f64; 3]; 3];
type Mat4 = [[f64; 4]; 4];
type Mat6 = [[f64; 6]; 6];
type Mat3x6 = [[f64; 6]; 3];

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
}
