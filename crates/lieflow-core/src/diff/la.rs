use rtgeomdl_basis::BasisError;

use crate::error::LieError;

#[inline]
pub(crate) fn map_internal_err(err: LieError) -> LieError {
    match err {
        LieError::NonFiniteInput => LieError::Basis(BasisError::NumericalOverflow),
        other => other,
    }
}

#[inline]
pub(crate) fn vec_all_finite<const N: usize>(v: &[f64; N]) -> bool {
    v.iter().all(|x| x.is_finite())
}

#[inline]
pub(crate) fn mat_all_finite<const N: usize>(m: &[[f64; N]; N]) -> bool {
    m.iter().all(|row| row.iter().all(|x| x.is_finite()))
}

#[inline]
pub(crate) fn vec_dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub(crate) fn vec_add<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline]
pub(crate) fn vec_sub<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = a[i] - b[i];
    }
    out
}

#[inline]
pub(crate) fn vec_scale<const N: usize>(s: f64, v: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = s * v[i];
    }
    out
}

#[inline]
pub(crate) fn vec_add_assign<const N: usize>(dst: &mut [f64; N], src: &[f64; N]) {
    for i in 0..N {
        dst[i] += src[i];
    }
}

#[inline]
pub(crate) fn vec_sub_assign<const N: usize>(dst: &mut [f64; N], src: &[f64; N]) {
    for i in 0..N {
        dst[i] -= src[i];
    }
}

#[inline]
pub(crate) fn vec_axpy<const N: usize>(dst: &mut [f64; N], a: f64, x: &[f64; N]) {
    for i in 0..N {
        dst[i] += a * x[i];
    }
}

#[inline]
pub(crate) fn mat_mul_vec<const N: usize>(m: &[[f64; N]; N], v: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for (row, dst) in m.iter().zip(out.iter_mut()) {
        let mut s = 0.0;
        for (&mij, &vj) in row.iter().zip(v.iter()) {
            s += mij * vj;
        }
        *dst = s;
    }
    out
}

#[inline]
pub(crate) fn mat_transpose_mul_vec<const N: usize>(m: &[[f64; N]; N], v: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for (row, &vi) in m.iter().zip(v.iter()) {
        for (dst, &mij) in out.iter_mut().zip(row.iter()) {
            *dst += mij * vi;
        }
    }
    out
}

#[inline]
pub(crate) fn mat_mul<const N: usize>(a: &[[f64; N]; N], b: &[[f64; N]; N]) -> [[f64; N]; N] {
    let mut out = [[0.0; N]; N];
    for (a_row, out_row) in a.iter().zip(out.iter_mut()) {
        for (&aik, b_row) in a_row.iter().zip(b.iter()) {
            for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += aik * bkj;
            }
        }
    }
    out
}

#[inline]
pub(crate) fn mat_scale<const N: usize>(s: f64, m: &[[f64; N]; N]) -> [[f64; N]; N] {
    let mut out = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            out[i][j] = s * m[i][j];
        }
    }
    out
}

#[inline]
pub(crate) fn mat_add_assign<const N: usize>(dst: &mut [[f64; N]; N], src: &[[f64; N]; N]) {
    for i in 0..N {
        for j in 0..N {
            dst[i][j] += src[i][j];
        }
    }
}

#[inline]
pub(crate) fn mat_sub_assign<const N: usize>(dst: &mut [[f64; N]; N], src: &[[f64; N]; N]) {
    for i in 0..N {
        for j in 0..N {
            dst[i][j] -= src[i][j];
        }
    }
}
