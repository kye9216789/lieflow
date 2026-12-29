use thiserror::Error;

#[derive(Debug, Error, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LieError {
    #[error("non-finite floating-point input")]
    NonFiniteInput,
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
}
