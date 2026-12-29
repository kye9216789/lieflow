use faer::linalg::solvers::{Llt, Solve};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Mat, Side as FaerSide};
use rtgeomdl_basis::{BasisError, CsrMatrix};

use crate::error::LieError;

pub(crate) fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, LieError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| LieError::NumericalOverflow)?;
    v.resize(len, val);
    Ok(v)
}

pub(crate) fn solve_spd_dense(
    n: usize,
    a_lower_row_major: &[f64],
    rhs: &[f64],
    out: &mut [f64],
) -> Result<bool, LieError> {
    let expected_a = n.checked_mul(n).ok_or(LieError::NumericalOverflow)?;
    if a_lower_row_major.len() != expected_a {
        return Err(LieError::DimensionMismatch {
            expected: expected_a,
            actual: a_lower_row_major.len(),
        });
    }
    if rhs.len() != n {
        return Err(LieError::DimensionMismatch {
            expected: n,
            actual: rhs.len(),
        });
    }
    if out.len() != n {
        return Err(LieError::OutputBufferTooSmall {
            required: n,
            actual: out.len(),
        });
    }
    if n == 0 {
        return Ok(true);
    }
    if !rhs.iter().all(|v| v.is_finite()) {
        return Err(LieError::NumericalOverflow);
    }

    let mut a = Mat::<f64>::zeros(n, n);
    for row in 0..n {
        let row_off = row * n;
        for col in 0..=row {
            let val = a_lower_row_major[row_off + col];
            if !val.is_finite() {
                return Ok(false);
            }
            a[(row, col)] = val;
        }
    }

    let llt = match Llt::new(a.as_ref(), FaerSide::Lower) {
        Ok(factor) => factor,
        Err(_) => return Ok(false),
    };

    let mut b = Mat::<f64>::zeros(n, 1);
    for (row, &val) in rhs.iter().enumerate() {
        b[(row, 0)] = val;
    }
    llt.solve_in_place(b.as_mut());

    for (row, dst) in out.iter_mut().enumerate() {
        let val = b[(row, 0)];
        if !val.is_finite() {
            return Ok(false);
        }
        *dst = val;
    }
    Ok(true)
}

pub fn csr_to_faer_csc(csr: &CsrMatrix) -> Result<SparseColMat<usize, f64>, LieError> {
    let max_idx = isize::MAX as usize;
    let nnz = csr.data.len();
    if csr.nrows > max_idx || csr.ncols > max_idx || nnz > max_idx {
        return Err(LieError::Basis(BasisError::InvalidRange {
            reason: "CSR dimensions exceed faer sparse index limit",
        }));
    }
    let col_ptrs_len =
        csr.ncols
            .checked_add(1)
            .ok_or(LieError::Basis(BasisError::InvalidRange {
                reason: "CSC column pointer length overflows usize",
            }))?;
    let mut col_ptrs = try_alloc_vec(col_ptrs_len, 0usize)?;
    let mut row_indices = try_alloc_vec(nnz, 0usize)?;
    let mut values = try_alloc_vec(nnz, 0.0_f64)?;
    let mut cursor = try_alloc_vec(csr.ncols, 0usize)?;
    csr.write_csc_into(&mut values, &mut row_indices, &mut col_ptrs, &mut cursor)?;

    for col in 0..csr.ncols {
        let start = col_ptrs[col];
        let end = col_ptrs[col + 1];
        for pair in row_indices[start..end].windows(2) {
            if pair[0] >= pair[1] {
                return Err(LieError::Basis(BasisError::InvalidRange {
                    reason: "duplicate or unsorted row index in CSC column",
                }));
            }
        }
    }

    let symbolic =
        SymbolicSparseColMat::new_checked(csr.nrows, csr.ncols, col_ptrs, None, row_indices);
    Ok(SparseColMat::new(symbolic, values))
}

pub(crate) type DenseMatrix = Mat<f64>;
pub(crate) fn solve_translation_lsq(
    a: &DenseMatrix,
    b: &DenseMatrix,
) -> Result<DenseMatrix, LieError> {
    use faer::linalg::solvers::SolveLstsq;
    let (m, free) = (a.nrows(), a.ncols());
    let solution = if free > 0 {
        let qr = a.col_piv_qr();
        let threshold = f64::EPSILON * m as f64 * qr.R()[(0, 0)].abs();
        if (0..free).any(|i| qr.R()[(i, i)].abs() <= threshold) {
            return Err(LieError::InvalidDomain);
        }
        qr.solve_lstsq(b)
    } else {
        Mat::zeros(0, 3)
    };
    Ok(solution)
}
