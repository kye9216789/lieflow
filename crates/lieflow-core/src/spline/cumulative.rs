use std::fmt;

use rtgeomdl_basis::basis::{basis_funs_into, ders_basis_funs_into, BasisWorkspace};
use rtgeomdl_basis::knot::validate_knot_vector;
use rtgeomdl_basis::BasisError;

use crate::error::LieError;

pub(crate) const MAX_SPLINE_DERIV_ORDER: usize = 3;
pub(crate) const MAX_CUM_DERIV_ORDER: usize = 4;
pub(crate) const STACK_DEGREE_LIMIT: usize = 16;
#[cfg(feature = "parallel")]
pub(crate) const PARALLEL_BATCH_THRESHOLD: usize = 256;

pub struct SplineWorkspace<'a> {
    knots: &'a [f64],
    degree: usize,
    max_order: usize,
    basis: BasisWorkspace<'a>,
    basis_lower: Option<BasisWorkspace<'a>>,
    basis_buf: Vec<f64>,
    left_buf: Vec<f64>,
    right_buf: Vec<f64>,
    ders_lower: Vec<f64>,
    cum: Vec<f64>,
}

impl fmt::Debug for SplineWorkspace<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplineWorkspace")
            .field("degree", &self.degree)
            .field("knots_len", &self.knots.len())
            .field("max_order", &self.max_order)
            .finish()
    }
}

impl Clone for SplineWorkspace<'_> {
    fn clone(&self) -> Self {
        let basis = BasisWorkspace::with_max_order(self.knots, self.degree, 0)
            .expect("validated SplineWorkspace knots");
        let basis_lower = self.basis_lower.as_ref().map(|_| {
            let lower_knots = &self.knots[1..self.knots.len() - 1];
            BasisWorkspace::with_max_order(lower_knots, self.degree - 1, self.max_order - 1)
                .expect("validated SplineWorkspace lower knots")
        });
        Self {
            knots: self.knots,
            degree: self.degree,
            max_order: self.max_order,
            basis,
            basis_lower,
            basis_buf: self.basis_buf.clone(),
            left_buf: self.left_buf.clone(),
            right_buf: self.right_buf.clone(),
            ders_lower: self.ders_lower.clone(),
            cum: self.cum.clone(),
        }
    }
}

impl<'a> SplineWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, LieError> {
        Self::with_max_order_inner(knots, degree, MAX_SPLINE_DERIV_ORDER)
    }

    pub(crate) fn with_max_order_inner(
        knots: &'a [f64],
        degree: usize,
        max_order: usize,
    ) -> Result<Self, LieError> {
        if degree == 0 {
            return Err(LieError::InvalidDegree { degree });
        }
        let stride = degree
            .checked_add(1)
            .ok_or(LieError::InvalidDegree { degree })?;
        let cum_len = (max_order + 1)
            .checked_mul(stride)
            .ok_or(LieError::InvalidDegree { degree })?;
        let basis = BasisWorkspace::with_max_order(knots, degree, 0)?;
        let (basis_lower, ders_lower_len) = if degree >= 2 && max_order >= 1 {
            let lower_knots = &knots[1..knots.len() - 1];
            let lower_ws =
                match BasisWorkspace::with_max_order(lower_knots, degree - 1, max_order - 1) {
                    Ok(ws) => Some(ws),
                    Err(BasisError::KnotMultiplicityTooHigh { .. }) => None,
                    Err(err) => return Err(err.into()),
                };
            let len = max_order
                .checked_mul(degree)
                .ok_or(LieError::InvalidDegree { degree })?;
            (lower_ws, len)
        } else {
            (None, 0)
        };
        Ok(Self {
            knots,
            degree,
            max_order,
            basis,
            basis_lower,
            basis_buf: vec![0.0; stride],
            left_buf: vec![0.0; stride],
            right_buf: vec![0.0; stride],
            ders_lower: vec![0.0; ders_lower_len],
            cum: vec![0.0; cum_len],
        })
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn knots(&self) -> &'a [f64] {
        self.knots
    }

    #[inline]
    pub(crate) fn matches(&self, degree: usize, knots: &[f64]) -> bool {
        if self.degree != degree {
            return false;
        }
        let ws_knots = self.knots;
        (std::ptr::eq(ws_knots.as_ptr(), knots.as_ptr()) && ws_knots.len() == knots.len())
            || ws_knots == knots
    }

    #[inline]
    #[cfg(feature = "diff")]
    pub(crate) fn cum_slice(&self, max_order: usize) -> &[f64] {
        let required = (max_order + 1) * (self.degree + 1);
        &self.cum[..required]
    }

    pub(crate) fn eval_cumulative(
        &mut self,
        span: usize,
        u: f64,
        max_order: usize,
    ) -> Result<&[f64], LieError> {
        let degree = self.degree;
        let stride = degree + 1;
        let required = (max_order + 1) * stride;
        let knots = self.knots;
        let u_max = knots[knots.len() - degree - 1];
        let use_workspace_span = u < knots[span + 1] || u == u_max;

        if use_workspace_span {
            let _ = self
                .basis
                .basis_funs_into(u, &mut self.basis_buf[..stride])?;
        } else {
            basis_funs_into(
                span,
                u,
                degree,
                knots,
                &mut self.basis_buf[..stride],
                &mut self.left_buf[..stride],
                &mut self.right_buf[..stride],
            )?;
        }
        suffix_sum_order0(degree, &self.basis_buf[..stride], &mut self.cum[..stride]);

        if max_order >= 1 {
            if degree == 1 {
                fill_degree_one_cum_ders(span, max_order, knots, &mut self.cum[..required])?;
            } else {
                let order_lo = max_order - 1;
                let lower_req = max_order * degree;
                if use_workspace_span {
                    if let Some(lower_ws) = self.basis_lower.as_mut() {
                        let _ = lower_ws.ders_basis_funs_into(
                            u,
                            order_lo,
                            &mut self.ders_lower[..lower_req],
                        )?;
                    } else {
                        let lower_knots = &knots[1..knots.len() - 1];
                        ders_basis_funs_into(
                            span - 1,
                            u,
                            degree - 1,
                            order_lo,
                            lower_knots,
                            &mut self.ders_lower[..lower_req],
                        )?;
                    }
                } else {
                    let lower_knots = &knots[1..knots.len() - 1];
                    ders_basis_funs_into(
                        span - 1,
                        u,
                        degree - 1,
                        order_lo,
                        lower_knots,
                        &mut self.ders_lower[..lower_req],
                    )?;
                }
                scale_telescoping_ders(
                    span,
                    degree,
                    max_order,
                    knots,
                    &self.ders_lower[..lower_req],
                    &mut self.cum[..required],
                )?;
            }
        }

        Ok(&self.cum[..required])
    }
}

#[inline]
fn safe_scale_div(p_f: f64, val: f64, k_left: f64, k_right: f64) -> Result<f64, LieError> {
    if val == 0.0 {
        return Ok(0.0);
    }
    let d = k_right - k_left;
    let out = if d == 0.0 {
        return Err(LieError::NumericalOverflow);
    } else if d.is_finite() {
        let factor = p_f / d;
        if factor.is_finite() {
            factor * val
        } else {
            (p_f * val) / d
        }
    } else {
        let hd = 0.5 * k_right - 0.5 * k_left;
        if hd == 0.0 || !hd.is_finite() {
            return Err(LieError::NumericalOverflow);
        }
        ((0.5 * p_f) / hd) * val
    };
    if !out.is_finite() {
        return Err(LieError::NumericalOverflow);
    }
    Ok(out)
}

#[inline]
fn suffix_sum_order0(degree: usize, basis: &[f64], cum_row0: &mut [f64]) {
    let mut acc = 0.0;
    for j in (0..=degree).rev() {
        acc += basis[j];
        cum_row0[j] = acc;
    }
}

#[inline]
fn fill_degree_one_cum_ders(
    span: usize,
    max_order: usize,
    knots: &[f64],
    cum: &mut [f64],
) -> Result<(), LieError> {
    let stride = 2;
    cum[stride] = 0.0;
    cum[stride + 1] = safe_scale_div(1.0, 1.0, knots[span], knots[span + 1])?;
    for r in 2..=max_order {
        let off = r * stride;
        cum[off] = 0.0;
        cum[off + 1] = 0.0;
    }
    Ok(())
}

#[inline]
fn scale_telescoping_ders(
    span: usize,
    degree: usize,
    max_order: usize,
    knots: &[f64],
    ders_lower: &[f64],
    cum: &mut [f64],
) -> Result<(), LieError> {
    let stride = degree + 1;
    let p_f = degree as f64;
    let base = span - degree;
    for r in 1..=max_order {
        let cum_off = r * stride;
        let lo_off = (r - 1) * degree;
        cum[cum_off] = 0.0;
        for j in 1..=degree {
            let i = base + j;
            cum[cum_off + j] = safe_scale_div(
                p_f,
                ders_lower[lo_off + (j - 1)],
                knots[i],
                knots[i + degree],
            )?;
        }
    }
    Ok(())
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

    let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
    let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
    let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
    basis_funs_into(
        span,
        u,
        degree,
        knots,
        &mut basis[..stride],
        &mut left[..stride],
        &mut right[..stride],
    )?;
    suffix_sum_order0(degree, &basis[..stride], &mut cum_out[..stride]);

    if max_order == 0 {
        return Ok(());
    }

    if degree == 1 {
        return fill_degree_one_cum_ders(span, max_order, knots, &mut cum_out[..required]);
    }

    let lower_knots = &knots[1..knots.len() - 1];
    let order_lo = max_order - 1;
    let lower_req = max_order * degree;
    let mut ders_lower = [0.0; MAX_CUM_DERIV_ORDER * STACK_DEGREE_LIMIT];
    ders_basis_funs_into(
        span - 1,
        u,
        degree - 1,
        order_lo,
        lower_knots,
        &mut ders_lower[..lower_req],
    )?;
    scale_telescoping_ders(
        span,
        degree,
        max_order,
        knots,
        &ders_lower[..lower_req],
        &mut cum_out[..required],
    )
}

pub(crate) fn validate_spline_inputs(
    degree: usize,
    knots: &[f64],
    num_ctrlpts: usize,
) -> Result<(f64, f64), LieError> {
    if degree == 0 {
        return Err(LieError::InvalidDegree { degree });
    }
    let min_required = degree
        .checked_add(1)
        .ok_or(LieError::InvalidDegree { degree })?;
    if num_ctrlpts < min_required {
        return Err(LieError::InsufficientControlPoses {
            min_required,
            actual: num_ctrlpts,
        });
    }
    let _expected = num_ctrlpts
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .ok_or(LieError::InvalidDegree { degree })?;
    validate_knot_vector(knots, degree, num_ctrlpts, false, true)
        .map_err(|_| LieError::InvalidKnotVector)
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
    let min_required = degree
        .checked_add(1)
        .ok_or(LieError::InvalidDegree { degree })?;
    if num_ctrlpts < min_required {
        return Err(LieError::InsufficientControlPoses {
            min_required,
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
        .ok_or(LieError::InvalidDegree { degree })?;
    let mut knots = Vec::with_capacity(knot_len);
    for i in 0..knot_len {
        let offset = (i as f64) - (degree as f64);
        let val = t0 + offset * dt;
        if !val.is_finite() {
            return Err(LieError::NonFiniteInput);
        }
        if i > 0 && val <= knots[i - 1] {
            return Err(LieError::InvalidKnotVector);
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
