use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use rtgeomdl_basis::{BasisError, CsrMatrix};

use crate::error::LieError;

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
    let mut col_ptrs = vec![0usize; col_ptrs_len];
    let mut row_indices = vec![0usize; nnz];
    let mut values = vec![0.0_f64; nnz];
    csr.write_csc_into(&mut col_ptrs, &mut row_indices, &mut values)?;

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
