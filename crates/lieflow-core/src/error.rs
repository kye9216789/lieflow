use rtgeomdl_basis::BasisError;
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum LieError {
    #[error("non-finite floating-point input")]
    NonFiniteInput,
    #[error("numerical overflow")]
    NumericalOverflow,
    #[error("quaternion norm is zero or collapsed under subnormal arithmetic")]
    ZeroNormQuaternion,
    #[error("invalid rotation matrix (orthogonality error: {orthogonality_err}, det: {det})")]
    InvalidRotationMatrix { orthogonality_err: f64, det: f64 },
    #[error("invalid homogeneous transform matrix")]
    InvalidTransformMatrix,
    #[error("Jacobian singularity at angle {angle}")]
    JacobianSingularity { angle: f64 },
    #[error("dimension mismatch (expected {expected}, got {actual})")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("invalid domain")]
    InvalidDomain,
    #[error(transparent)]
    Basis(#[from] BasisError),
    #[error("invalid spline degree {degree}")]
    InvalidDegree { degree: usize },
    #[error("insufficient control poses: need at least {min_required}, got {actual}")]
    InsufficientControlPoses { min_required: usize, actual: usize },
    #[error("invalid knot vector")]
    InvalidKnotVector,
    #[error("parameter {u} out of range [{start}, {end}]")]
    ParameterOutOfRange { u: f64, start: f64, end: f64 },
    #[error("output buffer too small: need at least {required}, got {actual}")]
    OutputBufferTooSmall { required: usize, actual: usize },
}
