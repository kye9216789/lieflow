#![forbid(unsafe_code)]

pub mod basis;
pub mod error;
pub mod knot;

pub use basis::{
    all_basis_funs, all_basis_funs_into, basis_funs, basis_funs_into, basis_matrix_csr,
    ders_basis_funs, ders_basis_funs_into, ders_one_basis_fun, find_span, find_span_from_hint,
    find_span_mult, find_span_side, find_span_unchecked, hodograph_matrix_csr, one_basis_fun,
    BasisWorkspace, CsrMatrix, Side,
};
pub use error::BasisError;
pub use knot::{
    approx_knots, average_knots, average_knots_with_end_ders, generate_periodic, generate_uniform,
    greville_abscissae, is_clamped, is_periodic_knots, merge_close_knots, multiplicity, normalize,
    unique_knots_and_mults, validate_knot_domain, validate_non_decreasing,
};
