pub(crate) fn vec3_cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn is_single_axis(v: &[f64; 3]) -> bool {
    let nonzero = usize::from(v[0] != 0.0) + usize::from(v[1] != 0.0) + usize::from(v[2] != 0.0);
    nonzero <= 1
}

pub(crate) fn vec3_norm_and_unit(v: &[f64; 3]) -> (f64, [f64; 3]) {
    let max_abs = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if max_abs == 0.0 {
        return (0.0, [0.0, 0.0, 0.0]);
    }
    let s0 = v[0] / max_abs;
    let s1 = v[1] / max_abs;
    let s2 = v[2] / max_abs;
    let scaled_norm = (s0 * s0 + s1 * s1 + s2 * s2).sqrt();
    let norm = max_abs * scaled_norm;
    (norm, [s0 / scaled_norm, s1 / scaled_norm, s2 / scaled_norm])
}

#[cfg(test)]
pub(crate) fn vec3_dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
pub(crate) fn vec3_norm_sq(v: &[f64; 3]) -> f64 {
    vec3_dot(v, v)
}

#[cfg(test)]
pub(crate) fn vec3_norm(v: &[f64; 3]) -> f64 {
    vec3_norm_sq(v).sqrt()
}

pub(crate) fn vec3_add(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(any(test, feature = "diff"))]
pub(crate) fn vec3_sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
pub(crate) fn vec3_scale(s: f64, v: &[f64; 3]) -> [f64; 3] {
    [s * v[0], s * v[1], s * v[2]]
}

pub(crate) fn vec3_neg(v: &[f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
}

pub(crate) fn vec3_all_finite(v: &[f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

pub(crate) fn vec6_all_finite(v: &[f64; 6]) -> bool {
    v.iter().all(|x| x.is_finite())
}

pub(crate) fn mat3_identity() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

pub(crate) fn mat3_zero() -> [[f64; 3]; 3] {
    [[0.0; 3]; 3]
}

pub(crate) fn mat3_outer(u: &[f64; 3]) -> [[f64; 3]; 3] {
    [
        [u[0] * u[0], u[0] * u[1], u[0] * u[2]],
        [u[1] * u[0], u[1] * u[1], u[1] * u[2]],
        [u[2] * u[0], u[2] * u[1], u[2] * u[2]],
    ]
}

pub(crate) fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub(crate) fn mat3_mul_vec(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn mat3_transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub(crate) fn mat3_add(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

pub(crate) fn mat3_sub(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] - b[i][j];
        }
    }
    out
}

pub(crate) fn mat3_scale(s: f64, m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = s * m[i][j];
        }
    }
    out
}

pub(crate) fn mat3_neg(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    mat3_scale(-1.0, m)
}

pub(crate) fn mat3_det(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(crate) fn mat3_frobenius_norm(m: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for row in m {
        for &x in row {
            sum += x * x;
        }
    }
    sum.sqrt()
}

pub(crate) fn mat3_all_finite(m: &[[f64; 3]; 3]) -> bool {
    m.iter().all(|row| row.iter().all(|x| x.is_finite()))
}

pub(crate) fn mat4_all_finite(m: &[[f64; 4]; 4]) -> bool {
    m.iter().all(|row| row.iter().all(|x| x.is_finite()))
}

pub(crate) fn mat6_identity() -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    let mut i = 0;
    while i < 6 {
        out[i][i] = 1.0;
        i += 1;
    }
    out
}

pub(crate) fn mat6_from_blocks(
    tl: &[[f64; 3]; 3],
    tr: &[[f64; 3]; 3],
    bl: &[[f64; 3]; 3],
    br: &[[f64; 3]; 3],
) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = tl[i][j];
            out[i][j + 3] = tr[i][j];
            out[i + 3][j] = bl[i][j];
            out[i + 3][j + 3] = br[i][j];
        }
    }
    out
}

pub(crate) fn mat6_neg(m: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = -m[i][j];
        }
    }
    out
}

pub(crate) fn mat6_all_finite(m: &[[f64; 6]; 6]) -> bool {
    m.iter().all(|row| row.iter().all(|x| x.is_finite()))
}

#[cfg(test)]
pub(crate) fn mat6_mul(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for (k, b_row) in b.iter().enumerate() {
                sum += a[i][k] * b_row[j];
            }
            out[i][j] = sum;
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn mat6_mul_vec(m: &[[f64; 6]; 6], v: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for (j, &vj) in v.iter().enumerate() {
            sum += m[i][j] * vj;
        }
        out[i] = sum;
    }
    out
}

#[cfg(test)]
pub(crate) fn mat6_sub(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = a[i][j] - b[i][j];
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn mat6_frobenius_norm(m: &[[f64; 6]; 6]) -> f64 {
    let mut sum = 0.0;
    for row in m {
        for &x in row {
            sum += x * x;
        }
    }
    sum.sqrt()
}

#[cfg(test)]
pub(crate) fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0;
            for (k, b_row) in b.iter().enumerate() {
                sum += a[i][k] * b_row[j];
            }
            out[i][j] = sum;
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn mat4_frobenius_diff(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> f64 {
    let mut sum = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            let d = a[i][j] - b[i][j];
            sum += d * d;
        }
    }
    sum.sqrt()
}
