use rtgeomdl_basis::basis::{ders_basis_funs_into, BasisWorkspace};
use rtgeomdl_basis::knot::validate_knot_domain;
use rtgeomdl_basis::BasisError;

use crate::error::LieError;

pub(crate) const MAX_SPLINE_DERIV_ORDER: usize = 3;
pub(crate) const STACK_DEGREE_LIMIT: usize = 16;
#[cfg(feature = "parallel")]
pub(crate) const PARALLEL_BATCH_THRESHOLD: usize = 256;

#[derive(Debug, Clone)]
pub struct SplineWorkspace<'a> {
    basis: BasisWorkspace<'a>,
    ders: Vec<f64>,
    cum: Vec<f64>,
}

impl<'a> SplineWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, LieError> {
        if degree == 0 {
            return Err(LieError::InvalidDegree { degree });
        }
        let basis = BasisWorkspace::with_max_order(knots, degree, MAX_SPLINE_DERIV_ORDER)?;
        let buf_len = (MAX_SPLINE_DERIV_ORDER + 1) * (degree + 1);
        Ok(Self {
            basis,
            ders: vec![0.0; buf_len],
            cum: vec![0.0; buf_len],
        })
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.basis.degree()
    }

    #[inline]
    pub fn knots(&self) -> &'a [f64] {
        self.basis.knots()
    }

    #[inline]
    pub(crate) fn matches(&self, degree: usize, knots: &[f64]) -> bool {
        if self.basis.degree() != degree {
            return false;
        }
        let ws_knots = self.basis.knots();
        (std::ptr::eq(ws_knots.as_ptr(), knots.as_ptr()) && ws_knots.len() == knots.len())
            || ws_knots == knots
    }

    pub(crate) fn eval_cumulative(
        &mut self,
        span: usize,
        u: f64,
        max_order: usize,
    ) -> Result<&[f64], LieError> {
        let degree = self.basis.degree();
        let stride = degree + 1;
        let required = (max_order + 1) * stride;
        self.basis
            .ders_basis_funs_into(span, u, max_order, &mut self.ders[..required])?;
        suffix_sum_ders(
            degree,
            max_order,
            &self.ders[..required],
            &mut self.cum[..required],
        );
        Ok(&self.cum[..required])
    }
}

#[inline]
pub(crate) fn suffix_sum_ders(degree: usize, max_order: usize, ders: &[f64], cum: &mut [f64]) {
    let stride = degree + 1;
    for r in 0..=max_order {
        let row_off = r * stride;
        let mut acc = 0.0;
        for j in (0..=degree).rev() {
            acc += ders[row_off + j];
            cum[row_off + j] = acc;
        }
    }
}

#[inline]
pub(crate) fn eval_cumulative_stack(
    span: usize,
    u: f64,
    degree: usize,
    max_order: usize,
    knots: &[f64],
    cum_out: &mut [f64],
) -> Result<(), LieError> {
    let stride = degree + 1;
    let required = (max_order + 1) * stride;
    let h = knots[span + 1] - knots[span];
    if max_order > 0 && (!h.is_finite() || !(1e-30..=1e30).contains(&h)) {
        let mut ws = SplineWorkspace::new(knots, degree)?;
        let cum = ws.eval_cumulative(span, u, max_order)?;
        cum_out[..required].copy_from_slice(cum);
        return Ok(());
    }
    let mut ders = [0.0; (MAX_SPLINE_DERIV_ORDER + 1) * (STACK_DEGREE_LIMIT + 1)];
    ders_basis_funs_into(span, u, degree, max_order, knots, &mut ders[..required])?;
    suffix_sum_ders(
        degree,
        max_order,
        &ders[..required],
        &mut cum_out[..required],
    );
    Ok(())
}

pub(crate) fn validate_spline_inputs(
    degree: usize,
    knots: &[f64],
    num_ctrlpts: usize,
) -> Result<(f64, f64), LieError> {
    if degree == 0 {
        return Err(LieError::InvalidDegree { degree });
    }
    if num_ctrlpts <= degree {
        return Err(LieError::InsufficientControlPoses {
            min_required: degree + 1,
            actual: num_ctrlpts,
        });
    }
    validate_knot_domain(knots, degree, num_ctrlpts).map_err(|_| LieError::InvalidKnotVector)
}

pub(crate) fn build_uniform_open_knots(
    degree: usize,
    num_ctrlpts: usize,
    dt: f64,
    t0: f64,
) -> Result<Vec<f64>, LieError> {
    if degree == 0 {
        return Err(LieError::InvalidDegree { degree });
    }
    if num_ctrlpts <= degree {
        return Err(LieError::InsufficientControlPoses {
            min_required: degree + 1,
            actual: num_ctrlpts,
        });
    }
    if !dt.is_finite() || !t0.is_finite() {
        return Err(LieError::NonFiniteInput);
    }
    if dt <= 0.0 {
        return Err(LieError::InvalidKnotVector);
    }
    let knot_len = num_ctrlpts
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .ok_or(LieError::InvalidKnotVector)?;
    let mut knots = Vec::with_capacity(knot_len);
    for i in 0..knot_len {
        let offset = (i as isize - degree as isize) as f64;
        let val = t0 + offset * dt;
        if !val.is_finite() {
            return Err(LieError::NonFiniteInput);
        }
        knots.push(val);
    }
    let _ = validate_spline_inputs(degree, &knots, num_ctrlpts)?;
    Ok(knots)
}

#[inline]
pub(crate) fn validate_order(max_order: usize) -> Result<(), LieError> {
    if max_order > MAX_SPLINE_DERIV_ORDER {
        return Err(LieError::Basis(BasisError::InvalidDerivativeOrder {
            order: max_order,
            min_order: 0,
            max_order: MAX_SPLINE_DERIV_ORDER,
        }));
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_param_in_domain(u: f64, domain: (f64, f64)) -> Result<(), LieError> {
    if !u.is_finite() || u < domain.0 || u > domain.1 {
        return Err(LieError::ParameterOutOfRange {
            u,
            start: domain.0,
            end: domain.1,
        });
    }
    Ok(())
}
