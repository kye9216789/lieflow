#![forbid(unsafe_code)]

#[cfg(feature = "diff")]
pub(crate) mod diff;
pub(crate) mod error;
pub(crate) mod lie;
#[cfg(all(feature = "diff", feature = "linalg"))]
pub(crate) mod linalg;
pub(crate) mod spline;

pub use crate::error::LieError;
pub use crate::lie::se3::SE3;
pub use crate::lie::so3::SO3;
#[cfg(all(feature = "diff", feature = "linalg"))]
pub use crate::linalg::csr_to_faer_csc;
pub use crate::spline::{SE3Jet, SE3Spline, SO3Jet, SO3Spline, SplineWorkspace};
#[cfg(feature = "diff")]
pub use diff::{DiffWorkspace, SE3JetCotangent, SE3JetTangent, SO3JetCotangent, SO3JetTangent};
pub use rtgeomdl_basis::{BasisError, CsrMatrix, Side};
