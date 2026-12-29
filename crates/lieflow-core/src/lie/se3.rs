use crate::error::LieError;
use crate::lie::mat::{
    mat3_add, mat3_mul, mat3_mul_vec, mat3_neg, mat3_scale, mat3_zero, mat4_all_finite,
    mat6_all_finite, mat6_from_blocks, mat6_identity, mat6_neg, vec3_add, vec3_all_finite,
    vec3_cross, vec3_neg, vec6_all_finite,
};
use crate::lie::so3::SO3;
use crate::lie::taylor::{se3_q_coeffs, SMALL_ANGLE_THRESHOLD};

const TRANSFORM_BOTTOM_ROW_TOL: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SE3 {
    rotation: SO3,
    translation: [f64; 3],
}

impl Default for SE3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl SE3 {
    pub fn identity() -> Self {
        Self {
            rotation: SO3::identity(),
            translation: [0.0, 0.0, 0.0],
        }
    }

    pub fn from_rot_trans(rotation: SO3, translation: [f64; 3]) -> Result<Self, LieError> {
        if !vec3_all_finite(&translation) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(Self {
            rotation,
            translation,
        })
    }

    pub fn from_matrix(m: &[[f64; 4]; 4]) -> Result<Self, LieError> {
        if !mat4_all_finite(m) {
            return Err(LieError::NonFiniteInput);
        }
        if m[3][0].abs() > TRANSFORM_BOTTOM_ROW_TOL
            || m[3][1].abs() > TRANSFORM_BOTTOM_ROW_TOL
            || m[3][2].abs() > TRANSFORM_BOTTOM_ROW_TOL
            || (m[3][3] - 1.0).abs() > TRANSFORM_BOTTOM_ROW_TOL
        {
            return Err(LieError::InvalidTransformMatrix);
        }
        let rot_mat = [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ];
        let rotation = SO3::from_matrix(&rot_mat)?;
        let translation = [m[0][3], m[1][3], m[2][3]];
        Ok(Self {
            rotation,
            translation,
        })
    }

    pub fn to_matrix(&self) -> [[f64; 4]; 4] {
        let r = self.rotation.to_matrix();
        let t = self.translation;
        [
            [r[0][0], r[0][1], r[0][2], t[0]],
            [r[1][0], r[1][1], r[1][2], t[1]],
            [r[2][0], r[2][1], r[2][2], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    pub fn rotation(&self) -> SO3 {
        self.rotation
    }

    pub fn translation(&self) -> [f64; 3] {
        self.translation
    }

    pub fn compose(&self, other: &Self) -> Self {
        let rotation = self.rotation.compose(&other.rotation);
        let translation = vec3_add(&self.rotation.act(&other.translation), &self.translation);
        Self {
            rotation,
            translation,
        }
    }

    pub fn inverse(&self) -> Self {
        let rot_inv = self.rotation.inverse();
        let trans_inv = vec3_neg(&rot_inv.act(&self.translation));
        Self {
            rotation: rot_inv,
            translation: trans_inv,
        }
    }

    pub fn act(&self, p: &[f64; 3]) -> [f64; 3] {
        vec3_add(&self.rotation.act(p), &self.translation)
    }

    pub fn hat(xi: &[f64; 6]) -> [[f64; 4]; 4] {
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let omega = SO3::hat(&theta);
        [
            [omega[0][0], omega[0][1], omega[0][2], rho[0]],
            [omega[1][0], omega[1][1], omega[1][2], rho[1]],
            [omega[2][0], omega[2][1], omega[2][2], rho[2]],
            [0.0, 0.0, 0.0, 0.0],
        ]
    }

    pub fn vee(mat: &[[f64; 4]; 4]) -> [f64; 6] {
        let rot_block = [
            [mat[0][0], mat[0][1], mat[0][2]],
            [mat[1][0], mat[1][1], mat[1][2]],
            [mat[2][0], mat[2][1], mat[2][2]],
        ];
        let theta = SO3::vee(&rot_block);
        [
            mat[0][3], mat[1][3], mat[2][3], theta[0], theta[1], theta[2],
        ]
    }

    #[inline]
    pub fn lie_bracket(a: &[f64; 6], b: &[f64; 6]) -> [f64; 6] {
        let rho_a = [a[0], a[1], a[2]];
        let theta_a = [a[3], a[4], a[5]];
        let rho_b = [b[0], b[1], b[2]];
        let theta_b = [b[3], b[4], b[5]];
        let ta_x_rb = vec3_cross(&theta_a, &rho_b);
        let ra_x_tb = vec3_cross(&rho_a, &theta_b);
        let ta_x_tb = vec3_cross(&theta_a, &theta_b);
        [
            ta_x_rb[0] + ra_x_tb[0],
            ta_x_rb[1] + ra_x_tb[1],
            ta_x_rb[2] + ra_x_tb[2],
            ta_x_tb[0],
            ta_x_tb[1],
            ta_x_tb[2],
        ]
    }

    #[inline]
    pub fn lie_bracket_transpose(u: &[f64; 6], z: &[f64; 6]) -> [f64; 6] {
        let rho_u = [u[0], u[1], u[2]];
        let theta_u = [u[3], u[4], u[5]];
        let z_rho = [z[0], z[1], z[2]];
        let z_theta = [z[3], z[4], z[5]];
        let out_rho = vec3_cross(&z_rho, &theta_u);
        let zr_x_ru = vec3_cross(&z_rho, &rho_u);
        let zt_x_tu = vec3_cross(&z_theta, &theta_u);
        [
            out_rho[0],
            out_rho[1],
            out_rho[2],
            zr_x_ru[0] + zt_x_tu[0],
            zr_x_ru[1] + zt_x_tu[1],
            zr_x_ru[2] + zt_x_tu[2],
        ]
    }

    #[inline]
    pub fn adjoint_inv_transpose_apply(&self, z: &[f64; 6]) -> [f64; 6] {
        let z_rho = [z[0], z[1], z[2]];
        let z_theta = [z[3], z[4], z[5]];
        let r_z_rho = self.rotation.act(&z_rho);
        let r_z_theta = self.rotation.act(&z_theta);
        let t_x_r_z_rho = vec3_cross(&self.translation, &r_z_rho);
        [
            r_z_rho[0],
            r_z_rho[1],
            r_z_rho[2],
            r_z_theta[0] + t_x_r_z_rho[0],
            r_z_theta[1] + t_x_r_z_rho[1],
            r_z_theta[2] + t_x_r_z_rho[2],
        ]
    }

    #[inline]
    pub(crate) fn adjoint_apply(&self, xi: &[f64; 6]) -> [f64; 6] {
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let r_rho = self.rotation.act(&rho);
        let r_theta = self.rotation.act(&theta);
        let t_x_r_theta = vec3_cross(&self.translation, &r_theta);
        [
            r_rho[0] + t_x_r_theta[0],
            r_rho[1] + t_x_r_theta[1],
            r_rho[2] + t_x_r_theta[2],
            r_theta[0],
            r_theta[1],
            r_theta[2],
        ]
    }

    #[inline]
    pub(crate) fn adjoint_inv_apply(&self, xi: &[f64; 6]) -> [f64; 6] {
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let t_x_theta = vec3_cross(&self.translation, &theta);
        let shifted = [
            rho[0] - t_x_theta[0],
            rho[1] - t_x_theta[1],
            rho[2] - t_x_theta[2],
        ];
        let r_inv = self.rotation.inverse();
        let out_rho = r_inv.act(&shifted);
        let out_theta = r_inv.act(&theta);
        [
            out_rho[0],
            out_rho[1],
            out_rho[2],
            out_theta[0],
            out_theta[1],
            out_theta[2],
        ]
    }

    pub fn exp(xi: &[f64; 6]) -> Result<Self, LieError> {
        if !vec6_all_finite(xi) {
            return Err(LieError::NonFiniteInput);
        }
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let rotation = SO3::exp(&theta)?;
        let jl = SO3::left_jacobian(&theta)?;
        let translation = mat3_mul_vec(&jl, &rho);
        if !vec3_all_finite(&translation) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(Self {
            rotation,
            translation,
        })
    }

    pub fn log(&self) -> Result<[f64; 6], LieError> {
        let theta = self.rotation.log();
        let jl_inv = SO3::left_jacobian_inv(&theta)?;
        let rho = mat3_mul_vec(&jl_inv, &self.translation);
        if !vec3_all_finite(&rho) {
            return Err(LieError::NonFiniteInput);
        }
        Ok([rho[0], rho[1], rho[2], theta[0], theta[1], theta[2]])
    }

    pub fn adjoint(&self) -> [[f64; 6]; 6] {
        let r = self.rotation.to_matrix();
        let t_hat_r = mat3_mul(&SO3::hat(&self.translation), &r);
        mat6_from_blocks(&r, &t_hat_r, &mat3_zero(), &r)
    }

    fn left_q_block(rho: &[f64; 3], theta: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        let (angle, u) = SO3::validated_norm_and_unit(theta)?;
        if angle < SMALL_ANGLE_THRESHOLD {
            let p = SO3::hat(rho);
            let (c1, c2, c3) = se3_q_coeffs(angle * angle);
            let omega = SO3::hat(theta);
            let omega2 = mat3_mul(&omega, &omega);
            let op = mat3_mul(&omega, &p);
            let po = mat3_mul(&p, &omega);
            let opo = mat3_mul(&op, &omega);
            let o2p = mat3_mul(&omega2, &p);
            let po2 = mat3_mul(&p, &omega2);
            let opo2 = mat3_mul(&op, &omega2);
            let o2po = mat3_mul(&o2p, &omega);

            let term0 = mat3_scale(0.5, &p);
            let term1 = mat3_scale(c1, &mat3_add(&mat3_add(&op, &po), &opo));
            let term2 = mat3_scale(
                c2,
                &mat3_add(&mat3_add(&o2p, &po2), &mat3_scale(-3.0, &opo)),
            );
            let term3 = mat3_scale(c3, &mat3_add(&opo2, &o2po));
            return Ok(mat3_add(
                &mat3_add(&term0, &term1),
                &mat3_add(&term2, &term3),
            ));
        }

        let rho_over_t = [rho[0] / angle, rho[1] / angle, rho[2] / angle];
        let p_over_t = SO3::hat(&rho_over_t);
        let sin_half = (0.5 * angle).sin();
        let sin_t = angle.sin();
        let cos_t = angle.cos();
        let two_sh2_over_t = (2.0 * sin_half * sin_half) / angle;
        let sinc = sin_t / angle;

        let alpha_p = two_sh2_over_t;
        let alpha_up = 1.0 - sinc;
        let alpha_upu = 2.0 * two_sh2_over_t - sin_t;
        let alpha_3 = 1.0 + 0.5 * cos_t - 1.5 * sinc;

        let unit_skew = SO3::hat(&u);
        let u2 = mat3_mul(&unit_skew, &unit_skew);
        let up = mat3_mul(&unit_skew, &p_over_t);
        let pu = mat3_mul(&p_over_t, &unit_skew);
        let upu = mat3_mul(&up, &unit_skew);
        let upu2 = mat3_mul(&up, &u2);
        let u2pu = mat3_mul(&mat3_mul(&u2, &p_over_t), &unit_skew);

        let term0 = mat3_scale(alpha_p, &p_over_t);
        let term1 = mat3_scale(alpha_up, &mat3_add(&up, &pu));
        let term2 = mat3_scale(alpha_upu, &upu);
        let term3 = mat3_scale(alpha_3, &mat3_add(&upu2, &u2pu));
        Ok(mat3_add(
            &mat3_add(&term0, &term1),
            &mat3_add(&term2, &term3),
        ))
    }

    pub fn left_jacobian(xi: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        if !vec6_all_finite(xi) {
            return Err(LieError::NonFiniteInput);
        }
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let jl_rot = SO3::left_jacobian(&theta)?;
        let q = Self::left_q_block(&rho, &theta)?;
        let out = mat6_from_blocks(&jl_rot, &q, &mat3_zero(), &jl_rot);
        if !mat6_all_finite(&out) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(out)
    }

    pub fn right_jacobian(xi: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        let neg_xi = [-xi[0], -xi[1], -xi[2], -xi[3], -xi[4], -xi[5]];
        Self::left_jacobian(&neg_xi)
    }

    pub fn left_jacobian_inv(xi: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        if !vec6_all_finite(xi) {
            return Err(LieError::NonFiniteInput);
        }
        let rho = [xi[0], xi[1], xi[2]];
        let theta = [xi[3], xi[4], xi[5]];
        let jl_inv = SO3::left_jacobian_inv(&theta)?;
        let q = Self::left_q_block(&rho, &theta)?;
        let upper_right = mat3_neg(&mat3_mul(&mat3_mul(&jl_inv, &q), &jl_inv));
        let out = mat6_from_blocks(&jl_inv, &upper_right, &mat3_zero(), &jl_inv);
        if !mat6_all_finite(&out) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(out)
    }

    pub fn right_jacobian_inv(xi: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        let neg_xi = [-xi[0], -xi[1], -xi[2], -xi[3], -xi[4], -xi[5]];
        Self::left_jacobian_inv(&neg_xi)
    }

    pub fn rplus(&self, delta: &[f64; 6]) -> Result<Self, LieError> {
        let composed = self.compose(&Self::exp(delta)?);
        if !vec3_all_finite(&composed.translation) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(composed)
    }

    pub fn rminus(&self, other: &Self) -> Result<[f64; 6], LieError> {
        let rel = other.inverse().compose(self);
        if !vec3_all_finite(&rel.translation) {
            return Err(LieError::NonFiniteInput);
        }
        rel.log()
    }

    pub fn lplus(delta: &[f64; 6], t: &Self) -> Result<Self, LieError> {
        let composed = Self::exp(delta)?.compose(t);
        if !vec3_all_finite(&composed.translation) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(composed)
    }

    pub fn lminus(&self, other: &Self) -> Result<[f64; 6], LieError> {
        let rel = self.compose(&other.inverse());
        if !vec3_all_finite(&rel.translation) {
            return Err(LieError::NonFiniteInput);
        }
        rel.log()
    }

    pub fn jacobian_compose_lhs(&self, rhs: &Self) -> [[f64; 6]; 6] {
        rhs.inverse().adjoint()
    }

    pub fn jacobian_compose_rhs() -> [[f64; 6]; 6] {
        mat6_identity()
    }

    pub fn jacobian_inverse(&self) -> [[f64; 6]; 6] {
        mat6_neg(&self.adjoint())
    }

    pub fn jacobian_act_transform(&self, p: &[f64; 3]) -> [[f64; 6]; 3] {
        let r = self.rotation.to_matrix();
        let neg_r_p_hat = mat3_neg(&mat3_mul(&r, &SO3::hat(p)));
        let mut out = [[0.0; 6]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = r[i][j];
                out[i][j + 3] = neg_r_p_hat[i][j];
            }
        }
        out
    }

    pub fn jacobian_act_point(&self) -> [[f64; 3]; 3] {
        self.rotation.to_matrix()
    }

    pub fn jacobian_rplus_lhs(delta: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        let ad = Self::exp(delta)?.inverse().adjoint();
        if !mat6_all_finite(&ad) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(ad)
    }

    pub fn jacobian_rplus_rhs(delta: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        Self::right_jacobian(delta)
    }

    pub fn jacobian_rminus_lhs(&self, other: &Self) -> Result<[[f64; 6]; 6], LieError> {
        let tau = self.rminus(other)?;
        Self::right_jacobian_inv(&tau)
    }

    pub fn jacobian_rminus_rhs(&self, other: &Self) -> Result<[[f64; 6]; 6], LieError> {
        let tau = self.rminus(other)?;
        Ok(mat6_neg(&Self::left_jacobian_inv(&tau)?))
    }

    pub fn jacobian_lplus_lhs(delta: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        Self::left_jacobian(delta)
    }

    pub fn jacobian_lplus_rhs(delta: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        let ad = Self::exp(delta)?.adjoint();
        if !mat6_all_finite(&ad) {
            return Err(LieError::NonFiniteInput);
        }
        Ok(ad)
    }

    pub fn jacobian_lminus_lhs(&self, other: &Self) -> Result<[[f64; 6]; 6], LieError> {
        let tau = self.lminus(other)?;
        Self::left_jacobian_inv(&tau)
    }

    pub fn jacobian_lminus_rhs(&self, other: &Self) -> Result<[[f64; 6]; 6], LieError> {
        let tau = self.lminus(other)?;
        Ok(mat6_neg(&Self::right_jacobian_inv(&tau)?))
    }
}
