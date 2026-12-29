use rtgeomdl_basis::BasisError;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LieError {
    NonFiniteInput,
    NumericalOverflow,
    ZeroNormQuaternion,
    InvalidRotationMatrix { orthogonality_err: f64, det: f64 },
    InvalidTransformMatrix,
    JacobianSingularity { angle: f64 },
    DimensionMismatch { expected: usize, actual: usize },
    InvalidDomain,
    Basis(BasisError),
    InvalidDegree { degree: usize },
    InsufficientControlPoses { min_required: usize, actual: usize },
    InvalidKnotVector,
    ParameterOutOfRange { u: f64, start: f64, end: f64 },
    OutputBufferTooSmall { required: usize, actual: usize },
}

impl From<BasisError> for LieError {
    fn from(error: BasisError) -> Self {
        Self::Basis(error)
    }
}
impl std::error::Error for LieError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Basis(error) => error.source(),
            _ => None,
        }
    }
}
impl fmt::Display for LieError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Basis(error) => fmt::Display::fmt(error, f),
            Self::NonFiniteInput => write!(f, "non-finite floating-point input"),
            Self::NumericalOverflow => write!(f, "numerical overflow"),
            Self::ZeroNormQuaternion => write!(
                f,
                "quaternion norm is zero or collapsed under subnormal arithmetic"
            ),
            Self::InvalidRotationMatrix {
                orthogonality_err,
                det,
            } => write!(
                f,
                "invalid rotation matrix (orthogonality error: {orthogonality_err}, det: {det})"
            ),
            Self::InvalidTransformMatrix => write!(f, "invalid homogeneous transform matrix"),
            Self::JacobianSingularity { angle } => {
                write!(f, "Jacobian singularity at angle {angle}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch (expected {expected}, got {actual})")
            }
            Self::InvalidDomain => write!(f, "invalid domain"),
            Self::InvalidDegree { degree } => write!(f, "invalid spline degree {degree}"),
            Self::InsufficientControlPoses {
                min_required,
                actual,
            } => write!(
                f,
                "insufficient control poses: need at least {min_required}, got {actual}"
            ),
            Self::InvalidKnotVector => write!(f, "invalid knot vector"),
            Self::ParameterOutOfRange { u, start, end } => {
                write!(f, "parameter {u} out of range [{start}, {end}]")
            }
            Self::OutputBufferTooSmall { required, actual } => write!(
                f,
                "output buffer too small: need at least {required}, got {actual}"
            ),
        }
    }
}
