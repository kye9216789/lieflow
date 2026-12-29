use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use rtgeomdl_basis::{BasisError, CsrMatrix};

use crate::error::LieError;

fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, LieError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| LieError::NumericalOverflow)?;
    v.resize(len, val);
    Ok(v)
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
