use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BasisError {
    InvalidDegree {
        degree: usize,
        num_ctrlpts: usize,
    },
    InvalidKnotVectorLength {
        expected: usize,
        actual: usize,
    },
    NonMonotonicKnotVector {
        index: usize,
        prev: f64,
        next: f64,
    },
    KnotMultiplicityTooHigh {
        knot: f64,
        multiplicity: usize,
        max_allowed: usize,
    },
    DegenerateDomain {
        start: f64,
        end: f64,
    },
    NonFiniteValue {
        context: &'static str,
        index: usize,
        value: f64,
    },
    ParameterOutOfDomain {
        u: f64,
        start: f64,
        end: f64,
    },
    InvalidSpan {
        span: usize,
        degree: usize,
        knots_len: usize,
    },
    InvalidBasisIndex {
        index: usize,
        max_index: usize,
    },
    OutputBufferMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidParameters {
        reason: &'static str,
    },
    InvalidDerivativeOrder {
        order: usize,
        min_order: usize,
        max_order: usize,
    },
    InvalidRange {
        reason: &'static str,
    },
    NumericalOverflow,
}

impl fmt::Display for BasisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidDegree {
                degree,
                num_ctrlpts,
            } => write!(
                f,
                "invalid degree {degree} for {num_ctrlpts} control points (must satisfy 1 <= degree < num_ctrlpts)"
            ),
            Self::InvalidKnotVectorLength { expected, actual } => write!(
                f,
                "invalid knot vector length: expected {expected}, got {actual}"
            ),
            Self::NonMonotonicKnotVector { index, prev, next } => write!(
                f,
                "knot vector must be non-decreasing, but knots[{index}] = {prev} > knots[{next_idx}] = {next}",
                next_idx = index + 1
            ),
            Self::KnotMultiplicityTooHigh {
                knot,
                multiplicity,
                max_allowed,
            } => write!(
                f,
                "knot value {knot} has multiplicity {multiplicity}, exceeding maximum allowed {max_allowed}"
            ),
            Self::DegenerateDomain { start, end } => write!(
                f,
                "degenerate parameter domain: start ({start}) >= end ({end})"
            ),
            Self::NonFiniteValue {
                context,
                index,
                value,
            } => write!(
                f,
                "non-finite value encountered in {context} at index {index}: {value}"
            ),
            Self::ParameterOutOfDomain { u, start, end } => {
                write!(f, "parameter u = {u} is outside the valid domain [{start}, {end}]")
            }
            Self::InvalidSpan {
                span,
                degree,
                knots_len,
            } => write!(
                f,
                "invalid knot span {span} for degree {degree} and knot vector length {knots_len}"
            ),
            Self::InvalidBasisIndex { index, max_index } => {
                write!(f, "invalid basis function index {index} (must be <= {max_index})")
            }
            Self::OutputBufferMismatch { expected, actual } => {
                write!(f, "output buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidParameters { reason } => write!(f, "invalid parameter array: {reason}"),
            Self::InvalidDerivativeOrder {
                order,
                min_order,
                max_order,
            } => write!(
                f,
                "invalid derivative order {order} (must satisfy {min_order} <= order <= {max_order})"
            ),
            Self::InvalidRange { reason } => write!(f, "invalid range or target value: {reason}"),
            Self::NumericalOverflow => write!(f, "numerical overflow in basis evaluation"),
        }
    }
}

impl std::error::Error for BasisError {}
