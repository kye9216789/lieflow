use crate::error::LieError;
use crate::lie::mat::{
    is_single_axis, mat3_add, mat3_all_finite, mat3_det, mat3_frobenius_norm, mat3_identity,
    mat3_mul, mat3_neg, mat3_outer, mat3_scale, mat3_sub, mat3_transpose, vec3_all_finite,
    vec3_cross, vec3_neg, vec3_norm_and_unit,
};
use crate::lie::taylor::{
    half_theta_cot_half_theta_coeff, jacobian_singularity_tol, one_minus_cos_over_theta_sq,
    sin_over_theta, theta_minus_sin_over_theta_cubed, SMALL_ANGLE_THRESHOLD,
};

const ROTATION_MATRIX_TOL: f64 = 1e-6;
const SMALL_QUAT_VEC_NORM: f64 = 1e-4;
const ACT_LARGE_SCALE_THRESHOLD: f64 = 1e150;
const ACT_SMALL_SCALE_THRESHOLD: f64 = 1e-150;
pub(crate) const MAX_OBLIQUE_ANGLE: f64 = 1.0e8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SO3 {
    w: f64,
    x: f64,
    y: f64,
    z: f64,
}

impl Default for SO3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl SO3 {
    pub fn identity() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    pub fn from_quaternion(w: f64, x: f64, y: f64, z: f64) -> Result<Self, LieError> {
        if !(w.is_finite() && x.is_finite() && y.is_finite() && z.is_finite()) {
            return Err(LieError::NonFiniteInput);
        }
        let norm_sq = w * w + x * x + y * y + z * z;
        if !norm_sq.is_finite() {
            return Err(LieError::NonFiniteInput);
        }
        if norm_sq < f64::MIN_POSITIVE {
            return Err(LieError::ZeroNormQuaternion);
        }
        let norm = norm_sq.sqrt();
        Ok(Self {
            w: w / norm,
            x: x / norm,
            y: y / norm,
            z: z / norm,
        })
    }

    pub fn from_matrix(r: &[[f64; 3]; 3]) -> Result<Self, LieError> {
        if !mat3_all_finite(r) {
            return Err(LieError::NonFiniteInput);
        }
        let rtr = mat3_mul(&mat3_transpose(r), r);
        let orthogonality_err = mat3_frobenius_norm(&mat3_sub(&rtr, &mat3_identity()));
        let det = mat3_det(r);
        if !orthogonality_err.is_finite()
            || !det.is_finite()
            || orthogonality_err > ROTATION_MATRIX_TOL
            || (det - 1.0).abs() > ROTATION_MATRIX_TOL
        {
            return Err(LieError::InvalidRotationMatrix {
                orthogonality_err,
                det,
            });
        }

        let trace = r[0][0] + r[1][1] + r[2][2];
        let (w, x, y, z) = if trace >= r[0][0] && trace >= r[1][1] && trace >= r[2][2] {
            let s = (1.0 + trace).sqrt() * 2.0;
            (
                0.25 * s,
                (r[2][1] - r[1][2]) / s,
                (r[0][2] - r[2][0]) / s,
                (r[1][0] - r[0][1]) / s,
            )
        } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
            let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
            (
                (r[2][1] - r[1][2]) / s,
                0.25 * s,
                (r[0][1] + r[1][0]) / s,
                (r[0][2] + r[2][0]) / s,
            )
        } else if r[1][1] >= r[2][2] {
            let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
            (
                (r[0][2] - r[2][0]) / s,
                (r[0][1] + r[1][0]) / s,
                0.25 * s,
                (r[1][2] + r[2][1]) / s,
            )
        } else {
            let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
            (
                (r[1][0] - r[0][1]) / s,
                (r[0][2] + r[2][0]) / s,
                (r[1][2] + r[2][1]) / s,
                0.25 * s,
            )
        };

        Self::from_quaternion(w, x, y, z)
    }

    pub fn to_matrix(&self) -> [[f64; 3]; 3] {
        let s = 2.0 / (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z);
        let sx = s * self.x;
        let sy = s * self.y;
        let sz = s * self.z;
        let xx = self.x * sx;
        let yy = self.y * sy;
        let zz = self.z * sz;
        let xy = self.x * sy;
        let xz = self.x * sz;
        let yz = self.y * sz;
        let wx = self.w * sx;
        let wy = self.w * sy;
        let wz = self.w * sz;
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ]
    }

    pub fn quaternion(&self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }

    pub fn compose(&self, other: &Self) -> Self {
        let w = self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z;
        let x = self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y;
        let y = self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x;
        let z = self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w;
        let norm = (w * w + x * x + y * y + z * z).sqrt();
        Self {
            w: w / norm,
            x: x / norm,
            y: y / norm,
            z: z / norm,
        }
    }

    pub fn inverse(&self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    fn act_unscaled(&self, p: &[f64; 3]) -> [f64; 3] {
        let v = [self.x, self.y, self.z];
        let v_cross_p = vec3_cross(&v, p);
        let t = [2.0 * v_cross_p[0], 2.0 * v_cross_p[1], 2.0 * v_cross_p[2]];
        let v_cross_t = vec3_cross(&v, &t);
        [
            p[0] + self.w * t[0] + v_cross_t[0],
            p[1] + self.w * t[1] + v_cross_t[1],
            p[2] + self.w * t[2] + v_cross_t[2],
        ]
    }

    pub fn act(&self, p: &[f64; 3]) -> [f64; 3] {
        let max_abs = p[0].abs().max(p[1].abs()).max(p[2].abs());
        if max_abs == 0.0 || !max_abs.is_finite() {
            return self.act_unscaled(p);
        }
        if !(ACT_SMALL_SCALE_THRESHOLD..=ACT_LARGE_SCALE_THRESHOLD).contains(&max_abs) {
            let scaled = [p[0] / max_abs, p[1] / max_abs, p[2] / max_abs];
            let rotated = self.act_unscaled(&scaled);
            return [
                rotated[0] * max_abs,
                rotated[1] * max_abs,
                rotated[2] * max_abs,
            ];
        }
        self.act_unscaled(p)
    }

    pub fn hat(omega: &[f64; 3]) -> [[f64; 3]; 3] {
        [
            [0.0, -omega[2], omega[1]],
            [omega[2], 0.0, -omega[0]],
            [-omega[1], omega[0], 0.0],
        ]
    }

    pub fn vee(skew: &[[f64; 3]; 3]) -> [f64; 3] {
        [
            0.5 * skew[2][1] - 0.5 * skew[1][2],
            0.5 * skew[0][2] - 0.5 * skew[2][0],
            0.5 * skew[1][0] - 0.5 * skew[0][1],
        ]
    }

    #[inline]
    pub fn lie_bracket(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
        vec3_cross(a, b)
    }

    #[inline]
    pub fn lie_bracket_transpose(u: &[f64; 3], z: &[f64; 3]) -> [f64; 3] {
        vec3_cross(z, u)
    }

    #[inline]
    pub fn adjoint_inv_transpose_apply(&self, z: &[f64; 3]) -> [f64; 3] {
        self.act(z)
    }

    pub(crate) fn validated_norm_and_unit(omega: &[f64; 3]) -> Result<(f64, [f64; 3]), LieError> {
        if !vec3_all_finite(omega) {
            return Err(LieError::NonFiniteInput);
        }
        let (theta, u) = vec3_norm_and_unit(omega);
        if !theta.is_finite() {
            return Err(LieError::NonFiniteInput);
        }
        if !is_single_axis(omega) && theta > MAX_OBLIQUE_ANGLE {
            return Err(LieError::InvalidDomain);
        }
        Ok((theta, u))
    }

    pub fn exp(omega: &[f64; 3]) -> Result<Self, LieError> {
        let (theta, u) = Self::validated_norm_and_unit(omega)?;
        let half_theta = 0.5 * theta;
        let w = half_theta.cos();
        let (x, y, z) = if theta < SMALL_ANGLE_THRESHOLD {
            let scale = 0.5 * sin_over_theta(half_theta * half_theta);
            (scale * omega[0], scale * omega[1], scale * omega[2])
        } else {
            let sin_half = half_theta.sin();
            (sin_half * u[0], sin_half * u[1], sin_half * u[2])
        };
        let norm = (w * w + x * x + y * y + z * z).sqrt();
        Ok(Self {
            w: w / norm,
            x: x / norm,
            y: y / norm,
            z: z / norm,
        })
    }

    pub fn log(&self) -> [f64; 3] {
        let (w, x, y, z) = if self.w < 0.0 {
            (-self.w, -self.x, -self.y, -self.z)
        } else {
            (self.w, self.x, self.y, self.z)
        };
        let v_norm_sq = x * x + y * y + z * z;
        let v_norm = v_norm_sq.sqrt();
        let factor = if v_norm < SMALL_QUAT_VEC_NORM {
            let u_sq = v_norm_sq / (w * w);
            (2.0 / w)
                * (1.0
                    + u_sq
                        * (-1.0 / 3.0
                            + u_sq * (1.0 / 5.0 + u_sq * (-1.0 / 7.0 + u_sq * (1.0 / 9.0)))))
        } else {
            2.0 * v_norm.atan2(w) / v_norm
        };
        [factor * x, factor * y, factor * z]
    }

    pub fn adjoint(&self) -> [[f64; 3]; 3] {
        self.to_matrix()
    }

    pub fn left_jacobian(omega: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        let (theta, u) = Self::validated_norm_and_unit(omega)?;
        if theta < SMALL_ANGLE_THRESHOLD {
            let theta_sq = theta * theta;
            let skew = Self::hat(omega);
            let skew_sq = mat3_mul(&skew, &skew);
            let c1 = one_minus_cos_over_theta_sq(theta_sq);
            let c2 = theta_minus_sin_over_theta_cubed(theta_sq);
            let term1 = mat3_scale(c1, &skew);
            let term2 = mat3_scale(c2, &skew_sq);
            return Ok(mat3_add(&mat3_identity(), &mat3_add(&term1, &term2)));
        }
        let sinc = theta.sin() / theta;
        let sin_half = (0.5 * theta).sin();
        let coeff_u = (2.0 * sin_half * sin_half) / theta;
        let unit_skew = Self::hat(&u);
        let unit_skew_sq = mat3_mul(&unit_skew, &unit_skew);
        let uu = mat3_outer(&u);
        let out = mat3_add(
            &mat3_sub(&uu, &mat3_scale(sinc, &unit_skew_sq)),
            &mat3_scale(coeff_u, &unit_skew),
        );
        if !mat3_all_finite(&out) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(out)
    }

    pub fn right_jacobian(omega: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Self::left_jacobian(&vec3_neg(omega))
    }

    pub fn left_jacobian_inv(omega: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        let (theta, u) = Self::validated_norm_and_unit(omega)?;
        if theta < SMALL_ANGLE_THRESHOLD {
            let coeff = half_theta_cot_half_theta_coeff(theta)?;
            let skew = Self::hat(omega);
            let skew_sq = mat3_mul(&skew, &skew);
            let term1 = mat3_scale(-0.5, &skew);
            let term2 = mat3_scale(coeff, &skew_sq);
            return Ok(mat3_add(&mat3_identity(), &mat3_add(&term1, &term2)));
        }
        let half = 0.5 * theta;
        let sin_half = half.sin();
        if sin_half.abs() <= jacobian_singularity_tol(half) {
            return Err(LieError::JacobianSingularity { angle: theta });
        }
        let gamma = (half * half.cos()) / sin_half;
        if !gamma.is_finite() {
            return Err(LieError::NonFiniteInput);
        }
        let unit_skew = Self::hat(&u);
        let unit_skew_sq = mat3_mul(&unit_skew, &unit_skew);
        let uu = mat3_outer(&u);
        let out = mat3_sub(
            &mat3_sub(&uu, &mat3_scale(gamma, &unit_skew_sq)),
            &mat3_scale(half, &unit_skew),
        );
        if !mat3_all_finite(&out) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(out)
    }

    pub fn right_jacobian_inv(omega: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Self::left_jacobian_inv(&vec3_neg(omega))
    }

    pub fn rplus(&self, delta: &[f64; 3]) -> Result<Self, LieError> {
        Ok(self.compose(&Self::exp(delta)?))
    }

    pub fn rminus(&self, other: &Self) -> [f64; 3] {
        other.inverse().compose(self).log()
    }

    pub fn lplus(delta: &[f64; 3], r: &Self) -> Result<Self, LieError> {
        Ok(Self::exp(delta)?.compose(r))
    }

    pub fn lminus(&self, other: &Self) -> [f64; 3] {
        self.compose(&other.inverse()).log()
    }

    pub fn jacobian_compose_lhs(&self, rhs: &Self) -> [[f64; 3]; 3] {
        rhs.inverse().adjoint()
    }

    pub fn jacobian_compose_rhs() -> [[f64; 3]; 3] {
        mat3_identity()
    }

    pub fn jacobian_inverse(&self) -> [[f64; 3]; 3] {
        mat3_neg(&self.adjoint())
    }

    pub fn jacobian_act_rot(&self, p: &[f64; 3]) -> [[f64; 3]; 3] {
        mat3_neg(&mat3_mul(&self.to_matrix(), &Self::hat(p)))
    }

    pub fn jacobian_act_point(&self) -> [[f64; 3]; 3] {
        self.to_matrix()
    }

    pub fn jacobian_rplus_lhs(delta: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Ok(Self::exp(delta)?.inverse().adjoint())
    }

    pub fn jacobian_rplus_rhs(delta: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Self::right_jacobian(delta)
    }

    pub fn jacobian_rminus_lhs(&self, other: &Self) -> Result<[[f64; 3]; 3], LieError> {
        Self::right_jacobian_inv(&self.rminus(other))
    }

    pub fn jacobian_rminus_rhs(&self, other: &Self) -> Result<[[f64; 3]; 3], LieError> {
        Ok(mat3_neg(&Self::left_jacobian_inv(&self.rminus(other))?))
    }

    pub fn jacobian_lplus_lhs(delta: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Self::left_jacobian(delta)
    }

    pub fn jacobian_lplus_rhs(delta: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        Ok(Self::exp(delta)?.adjoint())
    }

    pub fn jacobian_lminus_lhs(&self, other: &Self) -> Result<[[f64; 3]; 3], LieError> {
        Self::left_jacobian_inv(&self.lminus(other))
    }

    pub fn jacobian_lminus_rhs(&self, other: &Self) -> Result<[[f64; 3]; 3], LieError> {
        Ok(mat3_neg(&Self::right_jacobian_inv(&self.lminus(other))?))
    }
}
