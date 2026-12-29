use crate::error::LieError;

pub(crate) const SMALL_ANGLE_THRESHOLD: f64 = 0.8;
pub(crate) const SMALL_ANGLE_THRESHOLD_SQ: f64 = SMALL_ANGLE_THRESHOLD * SMALL_ANGLE_THRESHOLD;
pub(crate) const JACOBIAN_SINGULARITY_TOL: f64 = 1e-12;

fn horner(x: f64, coeffs: &[f64]) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

pub(crate) fn sin_over_theta(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5_040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let theta = theta_sq.sqrt();
        theta.sin() / theta
    }
}

pub(crate) fn one_minus_cos_over_theta_sq(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        1.0 / 2.0,
        -1.0 / 24.0,
        1.0 / 720.0,
        -1.0 / 40_320.0,
        1.0 / 3_628_800.0,
        -1.0 / 479_001_600.0,
        1.0 / 87_178_291_200.0,
        -1.0 / 20_922_789_888_000.0,
        1.0 / 6_402_373_705_728_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let half = 0.5 * theta_sq.sqrt();
        let sin_half = half.sin();
        2.0 * sin_half * sin_half / theta_sq
    }
}

pub(crate) fn theta_minus_sin_over_theta_cubed(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        1.0 / 6.0,
        -1.0 / 120.0,
        1.0 / 5_040.0,
        -1.0 / 362_880.0,
        1.0 / 39_916_800.0,
        -1.0 / 6_227_020_800.0,
        1.0 / 1_307_674_368_000.0,
        -1.0 / 355_687_428_096_000.0,
        1.0 / 121_645_100_408_832_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let theta = theta_sq.sqrt();
        (theta - theta.sin()) / (theta_sq * theta)
    }
}

pub(crate) fn half_theta_cot_half_theta_coeff(theta: f64) -> Result<f64, LieError> {
    const COEFFS: [f64; 12] = [
        1.0 / 12.0,
        1.0 / 720.0,
        1.0 / 30_240.0,
        1.0 / 1_209_600.0,
        1.0 / 47_900_160.0,
        691.0 / 1_307_674_368_000.0,
        1.0 / 74_724_249_600.0,
        3_617.0 / 10_670_622_842_880_000.0,
        43_867.0 / 5_109_094_217_170_944_000.0,
        174_611.0 / 802_857_662_698_291_200_000.0,
        77_683.0 / 14_101_100_039_391_805_440_000.0,
        236_364_091.0 / 1_693_824_136_731_743_669_452_800_000.0,
    ];
    if theta < SMALL_ANGLE_THRESHOLD {
        Ok(horner(theta * theta, &COEFFS))
    } else {
        let half = 0.5 * theta;
        let sin_half = half.sin();
        if sin_half.abs() <= JACOBIAN_SINGULARITY_TOL {
            return Err(LieError::JacobianSingularity { angle: theta });
        }
        let cos_half = half.cos();
        Ok(1.0 / (theta * theta) - cos_half / (2.0 * theta * sin_half))
    }
}

pub(crate) fn se3_q_coeffs(theta_sq: f64) -> (f64, f64, f64) {
    const C2_COEFFS: [f64; 9] = [
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        -1.0 / 87_178_291_200.0,
        1.0 / 20_922_789_888_000.0,
        -1.0 / 6_402_373_705_728_000.0,
        1.0 / 2_432_902_008_176_640_000.0,
    ];
    const C3_COEFFS: [f64; 9] = [
        1.0 / 120.0,
        -2.0 / 5_040.0,
        3.0 / 362_880.0,
        -4.0 / 39_916_800.0,
        5.0 / 6_227_020_800.0,
        -6.0 / 1_307_674_368_000.0,
        7.0 / 355_687_428_096_000.0,
        -8.0 / 121_645_100_408_832_000.0,
        9.0 / 51_090_942_171_709_440_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        let c1 = theta_minus_sin_over_theta_cubed(theta_sq);
        let c2 = horner(theta_sq, &C2_COEFFS);
        let c3 = horner(theta_sq, &C3_COEFFS);
        (c1, c2, c3)
    } else {
        let theta = theta_sq.sqrt();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let sin_half = (0.5 * theta).sin();
        let theta3 = theta_sq * theta;
        let theta4 = theta_sq * theta_sq;
        let theta5 = theta4 * theta;
        let c1 = (theta - sin_t) / theta3;
        let c2 = (theta_sq - 4.0 * sin_half * sin_half) / (2.0 * theta4);
        let c3 = (2.0 * theta - 3.0 * sin_t + theta * cos_t) / (2.0 * theta5);
        (c1, c2, c3)
    }
}
