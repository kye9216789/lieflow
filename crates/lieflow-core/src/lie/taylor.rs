use crate::error::LieError;

pub(crate) const SMALL_ANGLE_THRESHOLD: f64 = 1.6;
pub(crate) const SMALL_ANGLE_THRESHOLD_SQ: f64 = SMALL_ANGLE_THRESHOLD * SMALL_ANGLE_THRESHOLD;
pub(crate) const JACOBIAN_SINGULARITY_TOL: f64 = 1e-12;
const MAX_SINGULARITY_TOL: f64 = 1.0e-6;

pub(crate) fn jacobian_singularity_tol(half_angle: f64) -> f64 {
    JACOBIAN_SINGULARITY_TOL
        .max(16.0 * f64::EPSILON * half_angle)
        .min(MAX_SINGULARITY_TOL)
}

fn horner(x: f64, coeffs: &[f64]) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

pub(crate) fn sin_over_theta(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 12] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5_040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
        -1.0 / 121_645_100_408_832_000.0,
        1.0 / 51_090_942_171_709_440_000.0,
        -1.0 / 25_852_016_738_884_976_640_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let theta = theta_sq.sqrt();
        theta.sin() / theta
    }
}

pub(crate) fn one_minus_cos_over_theta_sq(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 12] = [
        1.0 / 2.0,
        -1.0 / 24.0,
        1.0 / 720.0,
        -1.0 / 40_320.0,
        1.0 / 3_628_800.0,
        -1.0 / 479_001_600.0,
        1.0 / 87_178_291_200.0,
        -1.0 / 20_922_789_888_000.0,
        1.0 / 6_402_373_705_728_000.0,
        -1.0 / 2_432_902_008_176_640_000.0,
        1.0 / 1_124_000_727_777_607_680_000.0,
        -1.0 / 620_448_401_733_239_439_360_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let theta = theta_sq.sqrt();
        let sin_half_inv = (0.5 * theta).sin() / theta;
        2.0 * sin_half_inv * sin_half_inv
    }
}

pub(crate) fn theta_minus_sin_over_theta_cubed(theta_sq: f64) -> f64 {
    const COEFFS: [f64; 12] = [
        1.0 / 6.0,
        -1.0 / 120.0,
        1.0 / 5_040.0,
        -1.0 / 362_880.0,
        1.0 / 39_916_800.0,
        -1.0 / 6_227_020_800.0,
        1.0 / 1_307_674_368_000.0,
        -1.0 / 355_687_428_096_000.0,
        1.0 / 121_645_100_408_832_000.0,
        -1.0 / 51_090_942_171_709_440_000.0,
        1.0 / 25_852_016_738_884_976_640_000.0,
        -1.0 / 15_511_210_043_330_985_984_000_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        horner(theta_sq, &COEFFS)
    } else {
        let theta = theta_sq.sqrt();
        let inv_t = 1.0 / theta;
        (1.0 - theta.sin() * inv_t) * inv_t * inv_t
    }
}

pub(crate) fn half_theta_cot_half_theta_coeff(theta: f64) -> Result<f64, LieError> {
    const COEFFS: [f64; 15] = [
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
        657_931.0 / 186_134_520_519_971_831_808_000_000.0,
        3_392_780_147.0 / 37_893_265_687_455_865_519_472_640_000_000.0,
        1_723_168_255_201.0 / 759_790_291_646_040_068_357_842_010_112_000_000.0,
    ];
    if theta < SMALL_ANGLE_THRESHOLD {
        Ok(horner(theta * theta, &COEFFS))
    } else {
        let half = 0.5 * theta;
        let sin_half = half.sin();
        if sin_half.abs() <= jacobian_singularity_tol(half) {
            return Err(LieError::JacobianSingularity { angle: theta });
        }
        let inv_t = 1.0 / theta;
        let cos_half = half.cos();
        let val = inv_t * inv_t - (0.5 * cos_half / sin_half) * inv_t;
        if !val.is_finite() {
            return Err(LieError::JacobianSingularity { angle: theta });
        }
        Ok(val)
    }
}

pub(crate) fn se3_q_coeffs(theta_sq: f64) -> (f64, f64, f64) {
    const C2_COEFFS: [f64; 12] = [
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        -1.0 / 87_178_291_200.0,
        1.0 / 20_922_789_888_000.0,
        -1.0 / 6_402_373_705_728_000.0,
        1.0 / 2_432_902_008_176_640_000.0,
        -1.0 / 1_124_000_727_777_607_680_000.0,
        1.0 / 620_448_401_733_239_439_360_000.0,
        -1.0 / 403_291_461_126_605_635_584_000_000.0,
    ];
    const C3_COEFFS: [f64; 12] = [
        1.0 / 120.0,
        -1.0 / 2_520.0,
        1.0 / 120_960.0,
        -1.0 / 9_979_200.0,
        1.0 / 1_245_404_160.0,
        -1.0 / 217_945_728_000.0,
        1.0 / 50_812_489_728_000.0,
        -1.0 / 15_205_637_551_104_000.0,
        1.0 / 5_676_771_352_412_160_000.0,
        -1.0 / 2_585_201_673_888_497_664_000.0,
        1.0 / 1_410_110_003_939_180_544_000_000.0,
        -1.0 / 907_405_787_534_862_680_064_000_000.0,
    ];
    if theta_sq < SMALL_ANGLE_THRESHOLD_SQ {
        let c1 = theta_minus_sin_over_theta_cubed(theta_sq);
        let c2 = horner(theta_sq, &C2_COEFFS);
        let c3 = horner(theta_sq, &C3_COEFFS);
        (c1, c2, c3)
    } else {
        let theta = theta_sq.sqrt();
        let inv_t = 1.0 / theta;
        let inv_t2 = inv_t * inv_t;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let sin_half_inv = (0.5 * theta).sin() * inv_t;
        let c1 = (1.0 - sin_t * inv_t) * inv_t2;
        let c2 = (0.5 - 2.0 * sin_half_inv * sin_half_inv) * inv_t2;
        let c3 = (1.0 + 0.5 * cos_t - 1.5 * sin_t * inv_t) * inv_t2 * inv_t2;
        (c1, c2, c3)
    }
}
