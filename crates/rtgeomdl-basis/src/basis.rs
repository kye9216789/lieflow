use crate::error::BasisError;
use crate::knot::validate_non_decreasing;

const STACK_DEGREE_LIMIT: usize = 16;
const MAX_LOCAL_KNOT: f64 = 1e300;
const MAX_DERIV_ORDER: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

pub fn find_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> Result<usize, BasisError> {
    let min_len =
        n.checked_add(degree)
            .and_then(|v| v.checked_add(2))
            .ok_or(BasisError::InvalidRange {
                reason: "knot vector length overflows usize",
            })?;
    if knots.len() < min_len {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_len,
            actual: knots.len(),
        });
    }

    let u_min = knots[degree];
    let u_max = knots[n + 1];
    if !u_min.is_finite() || !u_max.is_finite() || u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(BasisError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }

    if u == u_max {
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return Ok(span);
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if !knots[mid].is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "knots",
                index: mid,
                value: knots[mid],
            });
        }
        if !knots[mid + 1].is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "knots",
                index: mid + 1,
                value: knots[mid + 1],
            });
        }
        if knots[mid] > knots[mid + 1] {
            return Err(BasisError::NonMonotonicKnotVector {
                index: mid,
                prev: knots[mid],
                next: knots[mid + 1],
            });
        }
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return Ok(mid);
        }
    }

    let idx = low.min(knots.len().saturating_sub(2));
    Err(BasisError::NonMonotonicKnotVector {
        index: idx,
        prev: knots[idx],
        next: knots[idx + 1],
    })
}

#[inline]
pub fn find_span_unchecked(n: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    let u_max = knots[n + 1];
    if u >= u_max {
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return span;
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return mid;
        }
    }
    low.min(n)
}

#[inline]
pub fn find_span_from_hint(n: usize, degree: usize, u: f64, knots: &[f64], hint: usize) -> usize {
    if hint >= degree && hint <= n {
        if u >= knots[hint] && u < knots[hint + 1] {
            return hint;
        }
        let next = hint + 1;
        if next <= n && u >= knots[next] && u < knots[next + 1] {
            return next;
        }
    }
    find_span_unchecked(n, degree, u, knots)
}

#[inline]
fn span_recip_len(degree: usize) -> usize {
    degree * (degree + 1) / 2
}

#[inline]
fn fill_span_reciprocals(span: usize, degree: usize, knots: &[f64], recip: &mut [f64]) -> bool {
    let mut ok = true;
    let mut idx = 0;
    for j in 1..=degree {
        for r in 0..j {
            let d = knots[span + r + 1] - knots[span + r + 1 - j];
            if d == 0.0 {
                recip[idx] = 0.0;
            } else if d.is_finite() {
                let inv = 1.0 / d;
                if inv.is_finite() {
                    recip[idx] = inv;
                } else {
                    recip[idx] = 0.0;
                    ok = false;
                }
            } else {
                recip[idx] = 0.0;
                ok = false;
            }
            idx += 1;
        }
    }
    if !ok && !recip.is_empty() {
        recip[0] = f64::NAN;
    }
    ok
}

#[inline]
fn safe_knot_ratios(u: f64, k_left: f64, k_right: f64) -> (f64, f64) {
    let d = k_right - k_left;
    if d == 0.0 {
        return (0.0, 0.0);
    }
    if d.is_finite() {
        let dl = u - k_left;
        let dr = k_right - u;
        if dl.is_finite() && dr.is_finite() {
            return (dr / d, dl / d);
        }
    }
    let hl = 0.5 * k_left;
    let hr = 0.5 * k_right;
    let hu = 0.5 * u;
    let hd = hr - hl;
    if hd == 0.0 || !hd.is_finite() {
        (0.0, 0.0)
    } else {
        ((hr - hu) / hd, (hu - hl) / hd)
    }
}

#[inline]
fn safe_div_knot_span(num: f64, k_left: f64, k_right: f64) -> f64 {
    let d = k_right - k_left;
    if d == 0.0 {
        return 0.0;
    }
    if d.is_finite() {
        num / d
    } else {
        let hd = 0.5 * k_right - 0.5 * k_left;
        if hd == 0.0 || !hd.is_finite() {
            0.0
        } else {
            (0.5 * num) / hd
        }
    }
}

fn basis_funs_direct(span: usize, u: f64, degree: usize, knots: &[f64], basis: &mut [f64]) {
    basis[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = basis[r];
            basis[r] = saved + old * wr;
            saved = old * wl;
        }
        basis[j] = saved;
    }
}

fn all_basis_funs_direct(span: usize, u: f64, degree: usize, knots: &[f64], out: &mut [f64]) {
    let stride = degree + 1;
    out[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = out[r * stride + (j - 1)];
            out[r * stride + j] = saved + old * wr;
            saved = old * wl;
        }
        out[j * stride + j] = saved;
    }
}

#[allow(clippy::too_many_arguments)]
fn ders_basis_funs_direct(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
) {
    let stride = degree + 1;
    let du = order.min(degree);
    if order > degree {
        ders[(du + 1) * stride..].fill(0.0);
    }

    ndu[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = ndu[r * stride + (j - 1)];
            ndu[r * stride + j] = saved + old * wr;
            saved = old * wl;
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=degree {
        ders[j] = ndu[j * stride + degree];
    }
    if du == 0 {
        return;
    }

    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;
            let pk_u = pk as usize;
            let span_deg = pk_u + 1;
            let fac_k = span_deg as f64;

            if r >= k {
                let rk_u = rk as usize;
                let k_left = knots[span + rk_u + 1 - span_deg];
                let k_right = knots[span + rk_u + 1];
                let val = safe_div_knot_span(a[s1 * stride] * fac_k, k_left, k_right);
                a[s2 * stride] = val;
                d = val * ndu[rk_u * stride + pk_u];
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let k_left = knots[span + idx + 1 - span_deg];
                let k_right = knots[span + idx + 1];
                let diff = (a[s1 * stride + j] - a[s1 * stride + j - 1]) * fac_k;
                let val = safe_div_knot_span(diff, k_left, k_right);
                a[s2 * stride + j] = val;
                d += val * ndu[idx * stride + pk_u];
            }

            if r <= pk_u {
                let k_left = knots[span + r + 1 - span_deg];
                let k_right = knots[span + r + 1];
                let val = safe_div_knot_span(-a[s1 * stride + k - 1] * fac_k, k_left, k_right);
                a[s2 * stride + k] = val;
                d += val * ndu[r * stride + pk_u];
            }

            ders[k * stride + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn basis_funs_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    recip: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        basis_funs_direct(span, u, degree, knots, basis);
        return;
    }
    basis[0] = 1.0;
    let mut idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = basis[r] * recip[idx];
            idx += 1;
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn basis_funs_cached(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
    recip: &mut [f64],
    cached_span: &mut usize,
) {
    if *cached_span != span {
        fill_span_reciprocals(span, degree, knots, recip);
        *cached_span = span;
    }
    basis_funs_with_recip(span, u, degree, knots, recip, basis, left, right);
}

#[inline]
fn basis_funs_unchecked(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree <= 3 {
        let mut recip = [0.0; 6];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else if degree <= 7 {
        let mut recip = [0.0; 28];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else {
        let mut recip = vec![0.0; span_recip_len(degree)];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    }
}

pub fn find_span_side(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    side: Side,
) -> Result<usize, BasisError> {
    let span = find_span(n, degree, u, knots)?;
    match side {
        Side::Right => Ok(span),
        Side::Left => {
            if u == knots[degree] {
                return Ok(span);
            }
            let mut left_span = span;
            if knots[left_span] == u {
                while left_span > degree && knots[left_span] == u {
                    left_span -= 1;
                }
            }
            Ok(left_span)
        }
    }
}

pub fn find_span_mult(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<(usize, usize), BasisError> {
    let span = find_span(n, degree, u, knots)?;
    let mult = if knots[span] == u {
        let mut lo = span;
        while lo > 0 && knots[lo - 1] == u {
            lo -= 1;
        }
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - lo
    } else if span + 1 < knots.len() && knots[span + 1] == u {
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - (span + 1)
    } else {
        0
    };
    Ok((span, mult))
}

#[inline]
fn validate_span(span: usize, degree: usize, knots_len: usize) -> Result<usize, BasisError> {
    let stride = degree.checked_add(1).ok_or(BasisError::InvalidSpan {
        span,
        degree,
        knots_len,
    })?;
    let span_end = span.checked_add(degree).ok_or(BasisError::InvalidSpan {
        span,
        degree,
        knots_len,
    })?;
    if span < degree || span_end >= knots_len {
        return Err(BasisError::InvalidSpan {
            span,
            degree,
            knots_len,
        });
    }
    Ok(stride)
}

pub fn basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), BasisError> {
    let required = degree.checked_add(1).ok_or(BasisError::InvalidSpan {
        span,
        degree,
        knots_len: knots.len(),
    })?;
    if basis.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: basis.len(),
        });
    }
    if left.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: left.len(),
        });
    }
    if right.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: right.len(),
        });
    }
    let _ = validate_span(span, degree, knots.len())?;

    basis_funs_unchecked(span, u, degree, knots, basis, left, right);

    Ok(())
}

pub fn basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    let len = validate_span(span, degree, knots.len())?;
    let mut basis = vec![0.0; len];
    let mut left = vec![0.0; len];
    let mut right = vec![0.0; len];
    basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
    Ok(basis)
}

pub fn all_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), BasisError> {
    let stride = degree.checked_add(1).ok_or(BasisError::InvalidSpan {
        span,
        degree,
        knots_len: knots.len(),
    })?;
    let required_out = stride.checked_mul(stride).ok_or(BasisError::InvalidRange {
        reason: "basis table size overflows usize",
    })?;
    if out.len() < required_out {
        return Err(BasisError::OutputBufferMismatch {
            expected: required_out,
            actual: out.len(),
        });
    }
    if left.len() < stride {
        return Err(BasisError::OutputBufferMismatch {
            expected: stride,
            actual: left.len(),
        });
    }
    if right.len() < stride {
        return Err(BasisError::OutputBufferMismatch {
            expected: stride,
            actual: right.len(),
        });
    }
    let _ = validate_span(span, degree, knots.len())?;

    out[..required_out].fill(0.0);
    if degree <= 3 {
        let mut recip = [0.0; 6];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else if degree <= 7 {
        let mut recip = [0.0; 28];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else {
        let mut recip = vec![0.0; span_recip_len(degree)];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn all_basis_funs_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    recip: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        all_basis_funs_direct(span, u, degree, knots, out);
        return;
    }
    let stride = degree + 1;
    out[0] = 1.0;

    let mut idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = out[r * stride + (j - 1)] * recip[idx];
            idx += 1;
            out[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j * stride + j] = saved;
    }
}

pub fn all_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    let stride = validate_span(span, degree, knots.len())?;
    let total = stride.checked_mul(stride).ok_or(BasisError::InvalidRange {
        reason: "basis table size overflows usize",
    })?;
    let mut out = vec![0.0; total];
    if degree <= STACK_DEGREE_LIMIT {
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    } else {
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct DersBasisScratch {
    ndu: Vec<f64>,
    a: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    recip: Vec<f64>,
    local_knots: Vec<f64>,
    cached_span: usize,
}

impl DersBasisScratch {
    fn new(degree: usize) -> Self {
        let stride = degree + 1;
        Self {
            ndu: vec![0.0; stride * stride],
            a: vec![0.0; 2 * stride],
            left: vec![0.0; stride],
            right: vec![0.0; stride],
            recip: vec![0.0; span_recip_len(degree)],
            local_knots: vec![0.0; 2 * stride],
            cached_span: usize::MAX,
        }
    }

    #[inline]
    fn invalidate_cache(&mut self) {
        self.cached_span = usize::MAX;
    }
}

#[derive(Debug, Clone)]
pub struct BasisWorkspace<'a> {
    knots: &'a [f64],
    degree: usize,
    max_order: usize,
    scratch: DersBasisScratch,
}

impl<'a> BasisWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, BasisError> {
        Self::with_max_order(knots, degree, degree)
    }

    pub fn with_max_order(
        knots: &'a [f64],
        degree: usize,
        max_order: usize,
    ) -> Result<Self, BasisError> {
        if max_order > MAX_DERIV_ORDER {
            return Err(BasisError::InvalidDerivativeOrder {
                order: max_order,
                min_order: 0,
                max_order: MAX_DERIV_ORDER,
            });
        }
        let min_knots = degree.checked_add(1).and_then(|v| v.checked_mul(2)).ok_or(
            BasisError::InvalidRange {
                reason: "degree overflows knot vector length calculation",
            },
        )?;
        if knots.len() < min_knots {
            return Err(BasisError::InvalidKnotVectorLength {
                expected: min_knots,
                actual: knots.len(),
            });
        }
        validate_non_decreasing(knots)?;
        let num_ctrlpts = knots.len() - degree - 1;
        let u_min = knots[degree];
        let u_max = knots[num_ctrlpts];
        if u_min >= u_max {
            return Err(BasisError::DegenerateDomain {
                start: u_min,
                end: u_max,
            });
        }
        Ok(Self {
            knots,
            degree,
            max_order,
            scratch: DersBasisScratch::new(degree),
        })
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn max_order(&self) -> usize {
        self.max_order
    }

    #[inline]
    pub fn knots(&self) -> &'a [f64] {
        self.knots
    }

    pub fn basis_funs_into(
        &mut self,
        span: usize,
        u: f64,
        out: &mut [f64],
    ) -> Result<(), BasisError> {
        let required = self.degree + 1;
        if out.len() < required {
            return Err(BasisError::OutputBufferMismatch {
                expected: required,
                actual: out.len(),
            });
        }
        let _ = validate_span(span, self.degree, self.knots.len())?;
        let recip_len = span_recip_len(self.degree);
        basis_funs_cached(
            span,
            u,
            self.degree,
            self.knots,
            &mut out[..required],
            &mut self.scratch.left[..required],
            &mut self.scratch.right[..required],
            &mut self.scratch.recip[..recip_len],
            &mut self.scratch.cached_span,
        );
        Ok(())
    }

    pub fn ders_basis_funs_into(
        &mut self,
        span: usize,
        u: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<(), BasisError> {
        if order > self.max_order {
            return Err(BasisError::InvalidDerivativeOrder {
                order,
                min_order: 0,
                max_order: self.max_order,
            });
        }
        let stride = self.degree + 1;
        let required = order
            .checked_add(1)
            .and_then(|v| v.checked_mul(stride))
            .ok_or(BasisError::InvalidRange {
                reason: "derivative basis buffer size overflows usize",
            })?;
        if out.len() < required {
            return Err(BasisError::OutputBufferMismatch {
                expected: required,
                actual: out.len(),
            });
        }
        let _ = validate_span(span, self.degree, self.knots.len())?;
        let scale_h = ders_basis_funs_rescaled_with_scratch(
            span,
            u,
            self.degree,
            order,
            self.knots,
            &mut out[..required],
            &mut self.scratch,
        );
        if scale_h != 1.0 {
            let du = order.min(self.degree);
            for k in 1..=du {
                for entry in &mut out[k * stride..(k + 1) * stride] {
                    *entry = div_pow_k(*entry, scale_h, k);
                    if !entry.is_finite() {
                        return Err(BasisError::NumericalOverflow);
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn div_pow_k(mut val: f64, h: f64, k: usize) -> f64 {
    if h == 1.0 || val == 0.0 || k == 0 {
        return val;
    }
    for _ in 0..k {
        val /= h;
    }
    val
}

#[inline]
fn high_order_fact_bound(degree: usize, du: usize) -> f64 {
    let mut fact = 1.0_f64;
    for k in 0..du {
        fact *= 2.0 * ((degree - k) as f64);
        if !fact.is_finite() {
            return f64::INFINITY;
        }
    }
    fact
}

#[inline]
fn needs_ders_rescale(span: usize, degree: usize, order: usize, knots: &[f64]) -> bool {
    let du = order.min(degree);
    if du == 0 {
        return false;
    }
    let h = knots[span + 1] - knots[span];
    if !h.is_finite() || h <= 0.0 {
        return true;
    }
    if du <= 4 {
        !(1e-30..=1e30).contains(&h)
    } else {
        let exp = du.min(i32::MAX as usize) as i32;
        let h_pow = h.powi(exp);
        let inv_h_pow = (1.0 / h).powi(exp);
        if !h_pow.is_normal() || !inv_h_pow.is_finite() {
            return true;
        }
        let fact = high_order_fact_bound(degree, du);
        !(fact * inv_h_pow).is_finite()
    }
}

#[inline]
fn rescale_offset(val: f64, origin: f64, scale_h: f64) -> f64 {
    let diff = val - origin;
    let scaled = if diff.is_finite() {
        diff / scale_h
    } else {
        let half_diff = 0.5 * val - 0.5 * origin;
        let half_scale = 0.5 * scale_h;
        if half_scale > 0.0 {
            half_diff / half_scale
        } else if half_diff > 0.0 {
            MAX_LOCAL_KNOT
        } else {
            -MAX_LOCAL_KNOT
        }
    };
    scaled.clamp(-MAX_LOCAL_KNOT, MAX_LOCAL_KNOT)
}

#[inline]
fn ders_basis_funs_with_scratch(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    scratch: &mut DersBasisScratch,
) {
    let stride = degree + 1;
    let required = (order + 1) * stride;
    let recip_len = span_recip_len(degree);
    if scratch.cached_span != span {
        fill_span_reciprocals(span, degree, knots, &mut scratch.recip[..recip_len]);
        scratch.cached_span = span;
    }
    ders_basis_funs_kernel_with_recip(
        span,
        u,
        degree,
        order,
        knots,
        &scratch.recip[..recip_len],
        &mut ders[..required],
        &mut scratch.ndu[..stride * stride],
        &mut scratch.a[..2 * stride],
        &mut scratch.left[..stride],
        &mut scratch.right[..stride],
    );
}

#[inline]
fn ders_basis_funs_rescaled_with_scratch(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    scratch: &mut DersBasisScratch,
) -> f64 {
    if !needs_ders_rescale(span, degree, order, knots) {
        ders_basis_funs_with_scratch(span, u, degree, order, knots, ders, scratch);
        return 1.0;
    }
    let u0 = knots[span];
    let h = knots[span + 1] - u0;
    let mut scale_h = if h.is_finite() && h > 0.0 {
        h
    } else {
        0.5 * knots[span + 1] - 0.5 * u0
    };
    if !scale_h.is_finite() || scale_h <= 0.0 {
        ders_basis_funs_with_scratch(span, u, degree, order, knots, ders, scratch);
        return 1.0;
    }
    let du = order.min(degree);
    if du > 4 && high_order_fact_bound(degree, du) > 1e150 {
        let p_scale = (2 * degree).next_power_of_two() as f64;
        let shrunk = scale_h / p_scale;
        if shrunk.is_normal() {
            scale_h = shrunk;
        }
    }
    scratch.invalidate_cache();
    let local_len = 2 * degree + 2;
    let base = span - degree;
    for i in 0..local_len {
        scratch.local_knots[i] = rescale_offset(knots[base + i], u0, scale_h);
    }
    let u_loc = rescale_offset(u, u0, scale_h)
        .clamp(scratch.local_knots[degree], scratch.local_knots[degree + 1]);
    let stride = degree + 1;
    let required = (order + 1) * stride;
    let recip_len = span_recip_len(degree);
    fill_span_reciprocals(
        degree,
        degree,
        &scratch.local_knots[..local_len],
        &mut scratch.recip[..recip_len],
    );
    ders_basis_funs_kernel_with_recip(
        degree,
        u_loc,
        degree,
        order,
        &scratch.local_knots[..local_len],
        &scratch.recip[..recip_len],
        &mut ders[..required],
        &mut scratch.ndu[..stride * stride],
        &mut scratch.a[..2 * stride],
        &mut scratch.left[..stride],
        &mut scratch.right[..stride],
    );
    scratch.invalidate_cache();
    scale_h
}

pub fn ders_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
) -> Result<(), BasisError> {
    let stride = degree.checked_add(1).ok_or(BasisError::InvalidSpan {
        span,
        degree,
        knots_len: knots.len(),
    })?;
    let required = order
        .checked_add(1)
        .and_then(|v| v.checked_mul(stride))
        .ok_or(BasisError::InvalidRange {
            reason: "derivative basis buffer size overflows usize",
        })?;
    if ders.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: ders.len(),
        });
    }
    let _ = validate_span(span, degree, knots.len())?;

    let recip_len = span_recip_len(degree);
    if degree <= 3 {
        let mut ndu = [0.0; 16];
        let mut a = [0.0; 8];
        let mut left = [0.0; 4];
        let mut right = [0.0; 4];
        let mut recip = [0.0; 6];
        fill_span_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        );
    } else if degree <= 7 {
        let mut ndu = [0.0; 64];
        let mut a = [0.0; 16];
        let mut left = [0.0; 8];
        let mut right = [0.0; 8];
        let mut recip = [0.0; 28];
        fill_span_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        );
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut ndu = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut a = [0.0; 2 * (STACK_DEGREE_LIMIT + 1)];
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_span_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        );
    } else {
        let mut ndu = vec![0.0; stride * stride];
        let mut a = vec![0.0; 2 * stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        let mut recip = vec![0.0; recip_len];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip,
            &mut ders[..required],
            &mut ndu,
            &mut a,
            &mut left,
            &mut right,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ders_basis_funs_kernel_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    recip: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        ders_basis_funs_direct(span, u, degree, order, knots, ders, ndu, a);
        return;
    }
    let stride = degree + 1;
    let du = order.min(degree);
    if order > degree {
        ders[(du + 1) * stride..].fill(0.0);
    }

    ndu[0] = 1.0;
    let mut r_idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = ndu[r * stride + (j - 1)] * recip[r_idx];
            r_idx += 1;
            ndu[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=degree {
        ders[j] = ndu[j * stride + degree];
    }

    if du == 0 {
        return;
    }

    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;
            let pk_u = pk as usize;
            let fac_k = (pk_u + 1) as f64;
            let recip_row = (pk_u + 1) * pk_u / 2;

            if r >= k {
                let rk_u = rk as usize;
                let val = a[s1 * stride] * (fac_k * recip[recip_row + rk_u]);
                a[s2 * stride] = val;
                d = val * ndu[rk_u * stride + pk_u];
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let val = (a[s1 * stride + j] - a[s1 * stride + j - 1])
                    * (fac_k * recip[recip_row + idx]);
                a[s2 * stride + j] = val;
                d += val * ndu[idx * stride + pk_u];
            }

            if r <= pk_u {
                let val = -a[s1 * stride + k - 1] * (fac_k * recip[recip_row + r]);
                a[s2 * stride + k] = val;
                d += val * ndu[r * stride + pk_u];
            }

            ders[k * stride + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
}

pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    if order > MAX_DERIV_ORDER {
        return Err(BasisError::InvalidRange {
            reason: "derivative order exceeds maximum supported order (1024)",
        });
    }
    let stride = validate_span(span, degree, knots.len())?;
    let len = order
        .checked_add(1)
        .and_then(|v| v.checked_mul(stride))
        .ok_or(BasisError::InvalidRange {
            reason: "derivative basis buffer size overflows usize",
        })?;
    let mut ders = vec![0.0; len];
    ders_basis_funs_into(span, u, degree, order, knots, &mut ders)?;
    Ok(ders)
}

#[inline]
fn is_right_endpoint_left_limit(degree: usize, knots: &[f64], max_index: usize, u: f64) -> bool {
    let m = knots.len() - 1;
    if u == knots[m] {
        return true;
    }
    if let Some(min_domain_knots) = degree.checked_add(1).and_then(|v| v.checked_mul(2)) {
        if knots.len() >= min_domain_knots {
            let u_min = knots[degree];
            let u_max = knots[max_index + 1];
            if u_min < u_max && u == u_max {
                return true;
            }
        }
    }
    false
}

pub fn one_basis_fun(degree: usize, knots: &[f64], i: usize, u: f64) -> Result<f64, BasisError> {
    let min_knots = degree.checked_add(2).ok_or(BasisError::InvalidRange {
        reason: "degree overflows knot vector length calculation",
    })?;
    if knots.len() < min_knots {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_knots,
            actual: knots.len(),
        });
    }
    let m = knots.len() - 1;
    let max_index = m - degree - 1;
    if i > max_index {
        return Err(BasisError::InvalidBasisIndex {
            index: i,
            max_index,
        });
    }

    if !u.is_finite() {
        return Ok(0.0);
    }

    let left_limit = is_right_endpoint_left_limit(degree, knots, max_index, u);
    let out_of_support = if left_limit {
        u <= knots[i] || u > knots[i + degree + 1]
    } else {
        u < knots[i] || u >= knots[i + degree + 1]
    };
    if out_of_support {
        return Ok(0.0);
    }

    if degree <= STACK_DEGREE_LIMIT {
        let mut n_buf = [0.0; STACK_DEGREE_LIMIT + 1];
        Ok(one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            left_limit,
            &mut n_buf[..=degree],
        ))
    } else {
        let mut n_buf = vec![0.0; degree + 1];
        Ok(one_basis_fun_kernel(
            degree, knots, i, u, left_limit, &mut n_buf,
        ))
    }
}

fn one_basis_fun_kernel(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    left_limit: bool,
    n_buf: &mut [f64],
) -> f64 {
    for j in 0..=degree {
        let in_span = if left_limit {
            u > knots[i + j] && u <= knots[i + j + 1]
        } else {
            u >= knots[i + j] && u < knots[i + j + 1]
        };
        n_buf[j] = if in_span { 1.0 } else { 0.0 };
    }

    for k in 1..=degree {
        let mut saved = if n_buf[0] == 0.0 {
            0.0
        } else {
            let (_, wl) = safe_knot_ratios(u, knots[i], knots[i + k]);
            n_buf[0] * wl
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            if n_buf[j + 1] == 0.0 {
                n_buf[j] = saved;
                saved = 0.0;
            } else {
                let (wr, wl) = safe_knot_ratios(u, u_left, u_right);
                let val = n_buf[j + 1];
                n_buf[j] = saved + val * wr;
                saved = val * wl;
            }
        }
    }

    n_buf[0]
}

pub fn ders_one_basis_fun(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
) -> Result<Vec<f64>, BasisError> {
    let min_knots = degree.checked_add(2).ok_or(BasisError::InvalidRange {
        reason: "degree overflows knot vector length calculation",
    })?;
    if knots.len() < min_knots {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_knots,
            actual: knots.len(),
        });
    }
    let m = knots.len() - 1;
    let max_index = m - degree - 1;
    if i > max_index {
        return Err(BasisError::InvalidBasisIndex {
            index: i,
            max_index,
        });
    }

    if order > MAX_DERIV_ORDER {
        return Err(BasisError::InvalidRange {
            reason: "derivative order exceeds maximum supported order (1024)",
        });
    }

    let mut ders = vec![0.0; order + 1];
    if !u.is_finite() {
        return Ok(ders);
    }

    let left_limit = is_right_endpoint_left_limit(degree, knots, max_index, u);
    let out_of_support = if left_limit {
        u <= knots[i] || u > knots[i + degree + 1]
    } else {
        u < knots[i] || u >= knots[i + degree + 1]
    };
    if out_of_support {
        return Ok(ders);
    }

    let stride = degree + 1;
    if degree <= STACK_DEGREE_LIMIT {
        let mut n_tbl = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut nd = [0.0; STACK_DEGREE_LIMIT + 1];
        ders_one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            order,
            left_limit,
            &mut ders,
            &mut n_tbl[..stride * stride],
            &mut nd[..stride],
        );
    } else {
        let tbl_len = stride.checked_mul(stride).ok_or(BasisError::InvalidRange {
            reason: "basis table size overflows usize",
        })?;
        let mut n_tbl = vec![0.0; tbl_len];
        let mut nd = vec![0.0; stride];
        ders_one_basis_fun_kernel(
            degree, knots, i, u, order, left_limit, &mut ders, &mut n_tbl, &mut nd,
        );
    }

    if ders.iter().any(|v| !v.is_finite()) {
        let support = &knots[i..=i + degree + 1];
        if support.iter().all(|k| k.is_finite())
            && support.windows(2).all(|pair| pair[0] <= pair[1])
        {
            let mut local = vec![support[0]; degree];
            local.extend_from_slice(support);
            local.resize(local.len() + degree, support[degree + 1]);
            let part = if left_limit {
                local.partition_point(|&k| k < u)
            } else {
                local.partition_point(|&k| k <= u)
            };
            if part > 0 && part < local.len() {
                let span = part - 1;
                let jet = scaled_basis_jet(span, u, &local, degree, order.min(degree));
                let column = 2 * degree - span;
                for (dst, row) in ders.iter_mut().zip(jet.chunks_exact(stride)) {
                    *dst = row[column].to_f64();
                }
                if ders.iter().any(|v| v.is_nan()) {
                    recover_higher_derivatives(
                        span,
                        u,
                        &local,
                        degree,
                        order.min(degree),
                        column,
                        &mut ders,
                    )?;
                }
            }
        }
    }
    Ok(ders)
}

#[cfg(feature = "exact-recovery")]
fn recover_higher_derivatives(
    span: usize,
    u: f64,
    knots: &[f64],
    degree: usize,
    du: usize,
    column: usize,
    ders: &mut [f64],
) -> Result<(), BasisError> {
    let first = span - degree;
    let (rows, unit) = integer_basis_jet(first, degree, knots, u, du);
    let stride = degree + 1;
    let denom = &rows[..stride]
        .iter()
        .fold(num_bigint::BigInt::ZERO, |a, b| a + b);
    if denom == &num_bigint::BigInt::ZERO {
        return Err(BasisError::NumericalOverflow);
    }
    let denom_scaled = ScaledF64::from_integer(denom, 0);
    for (k, dst) in ders.iter_mut().take(du + 1).enumerate() {
        let num_scaled = ScaledF64::from_integer(&rows[k * stride + column], -(k as i32) * unit);
        *dst = num_scaled.div(denom_scaled).to_f64();
    }
    Ok(())
}

#[cfg(not(feature = "exact-recovery"))]
fn recover_higher_derivatives(
    _span: usize,
    _u: f64,
    _knots: &[f64],
    _degree: usize,
    _du: usize,
    _column: usize,
    _ders: &mut [f64],
) -> Result<(), BasisError> {
    Err(BasisError::NumericalOverflow)
}

#[allow(clippy::too_many_arguments)]
fn ders_one_basis_fun_kernel(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
    left_limit: bool,
    ders: &mut [f64],
    n_tbl: &mut [f64],
    nd: &mut [f64],
) {
    let stride = degree + 1;

    for j in 0..=degree {
        let in_span = if left_limit {
            u > knots[i + j] && u <= knots[i + j + 1]
        } else {
            u >= knots[i + j] && u < knots[i + j + 1]
        };
        n_tbl[j * stride] = if in_span { 1.0 } else { 0.0 };
    }

    for k in 1..=degree {
        let mut saved = if n_tbl[k - 1] == 0.0 {
            0.0
        } else {
            let (_, wl) = safe_knot_ratios(u, knots[i], knots[i + k]);
            n_tbl[k - 1] * wl
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            let next_val = n_tbl[(j + 1) * stride + (k - 1)];
            if next_val == 0.0 {
                n_tbl[j * stride + k] = saved;
                saved = 0.0;
            } else {
                let (wr, wl) = safe_knot_ratios(u, u_left, u_right);
                n_tbl[j * stride + k] = saved + next_val * wr;
                saved = next_val * wl;
            }
        }
    }

    ders[0] = n_tbl[degree];

    let du = order.min(degree);
    for k in 1..=du {
        for j in 0..=k {
            nd[j] = n_tbl[j * stride + (degree - k)];
        }

        for jj in 1..=k {
            let mut saved = if nd[0] == 0.0 {
                0.0
            } else {
                safe_div_knot_span(nd[0], knots[i], knots[i + degree - k + jj])
            };
            let factor = (degree - k + jj) as f64;
            for j in 0..=(k - jj) {
                let u_left = knots[i + j + 1];
                let u_right = knots[i + j + degree - k + jj + 1];
                if nd[j + 1] == 0.0 {
                    nd[j] = factor * saved;
                    saved = 0.0;
                } else {
                    let temp = safe_div_knot_span(nd[j + 1], u_left, u_right);
                    nd[j] = factor * (saved - temp);
                    saved = temp;
                }
            }
        }
        ders[k] = nd[0];
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
    pub nrows: usize,
    pub ncols: usize,
}

impl CsrMatrix {
    #[inline]
    pub fn as_csr_slices(&self) -> (&[f64], &[usize], &[usize]) {
        (&self.data, &self.indices, &self.indptr)
    }

    pub fn write_csc_into(
        &self,
        col_ptrs: &mut [usize],
        row_indices: &mut [usize],
        values: &mut [f64],
    ) -> Result<(), BasisError> {
        let required_ptrs = self.ncols.checked_add(1).ok_or(BasisError::InvalidRange {
            reason: "CSC column pointer length overflows usize",
        })?;
        let required_indptr = self.nrows.checked_add(1).ok_or(BasisError::InvalidRange {
            reason: "CSR row pointer length overflows usize",
        })?;
        let nnz = self.data.len();
        if self.indices.len() != nnz {
            return Err(BasisError::InvalidRange {
                reason: "CSR data and indices length mismatch",
            });
        }
        if self.indptr.len() != required_indptr {
            return Err(BasisError::InvalidRange {
                reason: "inconsistent CSR indptr length",
            });
        }
        if self.indptr[0] != 0 {
            return Err(BasisError::InvalidRange {
                reason: "CSR indptr must start at 0",
            });
        }
        if self.indptr.windows(2).any(|w| w[0] > w[1]) {
            return Err(BasisError::InvalidRange {
                reason: "CSR indptr must be non-decreasing",
            });
        }
        if self.indptr[self.nrows] != nnz {
            return Err(BasisError::InvalidRange {
                reason: "CSR indptr end does not match nnz",
            });
        }
        for &col in &self.indices {
            if col >= self.ncols {
                return Err(BasisError::InvalidRange {
                    reason: "CSR column index out of bounds",
                });
            }
        }
        if col_ptrs.len() < required_ptrs {
            return Err(BasisError::OutputBufferMismatch {
                expected: required_ptrs,
                actual: col_ptrs.len(),
            });
        }
        if row_indices.len() < nnz {
            return Err(BasisError::OutputBufferMismatch {
                expected: nnz,
                actual: row_indices.len(),
            });
        }
        if values.len() < nnz {
            return Err(BasisError::OutputBufferMismatch {
                expected: nnz,
                actual: values.len(),
            });
        }

        col_ptrs[..required_ptrs].fill(0);
        for &col in &self.indices {
            col_ptrs[col + 1] += 1;
        }
        for c in 0..self.ncols {
            col_ptrs[c + 1] += col_ptrs[c];
        }

        for row in 0..self.nrows {
            let start = self.indptr[row];
            let end = self.indptr[row + 1];
            for idx in start..end {
                let col = self.indices[idx];
                let dst = col_ptrs[col];
                col_ptrs[col] = dst + 1;
                row_indices[dst] = row;
                values[dst] = self.data[idx];
            }
        }

        for c in (1..=self.ncols).rev() {
            col_ptrs[c] = col_ptrs[c - 1];
        }
        col_ptrs[0] = 0;

        Ok(())
    }
}

pub fn basis_matrix_csr(
    knots: &[f64],
    degree: usize,
    params: &[f64],
    deriv_order: usize,
) -> Result<CsrMatrix, BasisError> {
    let min_knots =
        degree
            .checked_add(1)
            .and_then(|v| v.checked_mul(2))
            .ok_or(BasisError::InvalidRange {
                reason: "degree overflows knot vector length calculation",
            })?;
    if knots.len() < min_knots {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_knots,
            actual: knots.len(),
        });
    }
    if let Some((index, &value)) = knots.iter().enumerate().find(|(_, k)| !k.is_finite()) {
        return Err(BasisError::NonFiniteValue {
            context: "knots",
            index,
            value,
        });
    }
    for i in 1..knots.len() {
        if knots[i] < knots[i - 1] {
            return Err(BasisError::NonMonotonicKnotVector {
                index: i - 1,
                prev: knots[i - 1],
                next: knots[i],
            });
        }
    }

    let ncols = knots.len() - degree - 1;
    let n = ncols - 1;
    let u_min = knots[degree];
    let u_max = knots[ncols];
    if u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }

    let nrows = params.len();
    if nrows == 0 {
        return Ok(CsrMatrix {
            data: Vec::new(),
            indices: Vec::new(),
            indptr: vec![0],
            nrows: 0,
            ncols,
        });
    }

    for &u in params {
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(BasisError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    let p1 = degree + 1;
    if deriv_order > degree {
        return Ok(CsrMatrix {
            data: Vec::new(),
            indices: Vec::new(),
            indptr: vec![0; nrows + 1],
            nrows,
            ncols,
        });
    }

    let nnz = nrows.checked_mul(p1).ok_or(BasisError::InvalidRange {
        reason: "sparse basis matrix size overflows usize",
    })?;
    let mut data = Vec::with_capacity(nnz);
    let mut indices = Vec::with_capacity(nnz);
    let mut indptr = Vec::with_capacity(nrows + 1);
    indptr.push(0);

    let mut hint = degree;
    if deriv_order == 0 {
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        for &u in params {
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
            let first = span - degree;
            data.extend_from_slice(&basis);
            for j in 0..p1 {
                indices.push(first + j);
            }
            indptr.push(data.len());
        }
    } else {
        let mut scratch = DersBasisScratch::new(degree);
        let mut ders = vec![0.0_f64; (deriv_order + 1) * p1];
        let row_off = deriv_order * p1;
        for &u in params {
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            ders_basis_funs_with_scratch(
                span,
                u,
                degree,
                deriv_order,
                knots,
                &mut ders,
                &mut scratch,
            );
            let first = span - degree;
            data.extend_from_slice(&ders[row_off..row_off + p1]);
            for j in 0..p1 {
                indices.push(first + j);
            }
            indptr.push(data.len());
        }
    }

    Ok(CsrMatrix {
        data,
        indices,
        indptr,
        nrows,
        ncols,
    })
}

#[derive(Clone, Copy)]
struct ScaledF64 {
    m: f64,
    lo: f64,
    e: i32,
}

impl ScaledF64 {
    const ZERO: Self = Self {
        lo: 0.0,
        m: 0.0,
        e: 0,
    };

    #[inline]
    fn from_f64(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self {
                lo: 0.0,
                m: x,
                e: 0,
            };
        }
        let bits = x.to_bits();
        let sign = bits & (1u64 << 63);
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        if raw_exp == 0 {
            let scaled = x * f64::from_bits((1023u64 + 64) << 52);
            let sb = scaled.to_bits();
            let s_exp = ((sb >> 52) & 0x7ff) as i32;
            let mant = f64::from_bits(sign | (1022u64 << 52) | (sb & 0x000f_ffff_ffff_ffff));
            Self {
                m: mant,
                lo: 0.0,
                e: s_exp - 1022 - 64,
            }
        } else {
            let mant = f64::from_bits(sign | (1022u64 << 52) | (bits & 0x000f_ffff_ffff_ffff));
            Self {
                m: mant,
                lo: 0.0,
                e: raw_exp - 1022,
            }
        }
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let hi = a + b;
        let v = hi - a;
        (hi, (a - (hi - v)) + (b - v))
    }

    fn normalize(m: f64, lo: f64, e: i32) -> Self {
        let (hi, rem) = Self::two_sum(m, lo);
        let mut s = Self::from_f64(hi);
        if hi != 0.0 {
            if rem != 0.0 {
                s.lo = rem * 2.0_f64.powi(-s.e);
            }
            s.e = e.saturating_add(s.e);
        }
        s
    }

    fn add(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        let (a, b) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = a.e - b.e;
        if diff > 110 {
            return a;
        }
        let scale = f64::from_bits(((1023 - diff) as u64) << 52);
        let (hi, err) = Self::two_sum(a.m, b.m * scale);
        Self::normalize(hi, err + (a.lo + b.lo * scale), a.e)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            m: -rhs.m,
            lo: -rhs.lo,
            e: rhs.e,
        })
    }

    fn mul(self, rhs: Self) -> Self {
        let hi = self.m * rhs.m;
        let err = self.m.mul_add(rhs.m, -hi) + (self.m * rhs.lo + self.lo * rhs.m);
        Self::normalize(hi, err, self.e.saturating_add(rhs.e))
    }

    fn div(self, rhs: Self) -> Self {
        let q = self.m / rhs.m;
        let err = (-q).mul_add(rhs.m, self.m) + (self.lo - q * rhs.lo);
        Self::normalize(q, err / rhs.m, self.e.saturating_sub(rhs.e))
    }

    fn subnormal_units(self) -> f64 {
        self.m * f64::from_bits(((1023 + self.e + 1074) as u64) << 52)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        if self.m == 0.0 || !self.m.is_finite() {
            return self.m;
        }
        if self.e > 1024 {
            return if self.m.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if self.e == 1024 {
            return (self.m * 2.0) * f64::from_bits(2046u64 << 52);
        }
        if self.e >= -1021 {
            return self.m * f64::from_bits(((1023 + self.e) as u64) << 52);
        }
        if self.e < -1074 {
            return 0.0_f64.copysign(self.m);
        }
        let units = self.subnormal_units();
        let nearest = if units.fract().abs() == 0.5 && self.lo != 0.0 {
            if self.lo > 0.0 {
                units.ceil()
            } else {
                units.floor()
            }
        } else {
            units.round_ties_even()
        };
        nearest * f64::from_bits(1)
    }

    #[cfg(feature = "exact-recovery")]
    fn from_integer(x: &num_bigint::BigInt, unit: i32) -> Self {
        let shift = x.bits().saturating_sub(106) as usize;
        let top = u128::try_from(x.magnitude() >> shift).expect("at most 106 bits");
        let hi = (top >> 53) as f64;
        let lo = (top & ((1u128 << 53) - 1)) as f64;
        let sign = if x.sign() == num_bigint::Sign::Minus {
            -1.0
        } else {
            1.0
        };
        Self::normalize(
            sign * hi * 9_007_199_254_740_992.0,
            sign * lo,
            unit + shift as i32,
        )
    }
}

#[cfg(feature = "exact-recovery")]
fn integer_grid(values: impl Iterator<Item = f64>) -> (Vec<num_bigint::BigInt>, i32) {
    use num_bigint::BigInt;
    let parts: Vec<_> = values
        .map(|x| {
            let bits = x.abs().to_bits();
            let exponent = (bits >> 52) as i32;
            let mut m = bits & ((1u64 << 52) - 1);
            if exponent != 0 {
                m |= 1u64 << 52;
            }
            if m == 0 {
                return (0, 0);
            }
            let shift = m.trailing_zeros();
            let signed = (m >> shift) as i64;
            (
                if x.is_sign_negative() {
                    -signed
                } else {
                    signed
                },
                exponent.max(1) - 1075 + shift as i32,
            )
        })
        .collect();
    let unit = parts
        .iter()
        .filter(|(m, _)| *m != 0)
        .map(|(_, e)| *e)
        .min()
        .unwrap_or(0);
    let grid = parts
        .into_iter()
        .map(|(m, e)| BigInt::from(m) << (e - unit).max(0) as usize)
        .collect();
    (grid, unit)
}

#[cfg(feature = "exact-recovery")]
fn integer_basis_jet(
    first: usize,
    p: usize,
    knots: &[f64],
    t: f64,
    du: usize,
) -> (Vec<num_bigint::BigInt>, i32) {
    use num_bigint::BigInt;
    use num_integer::Integer;
    let (grid, unit) =
        integer_grid(std::iter::once(t).chain(knots[first + 1..=first + 2 * p].iter().copied()));
    let n = p + 1;
    let mut rows = vec![BigInt::ZERO; (du + 1) * n];
    rows[p] = 1.into();
    for q in 1..=p {
        let start = p - q;
        let widths: Vec<_> = (start + 1..=p).map(|j| &grid[j + q] - &grid[j]).collect();
        let common = widths.iter().fold(BigInt::from(1), |x, d| x.lcm(d));
        let factors: Vec<_> = widths.iter().map(|d| &common / d).collect();
        for k in (0..=du.min(q)).rev() {
            let mut left = BigInt::ZERO;
            for j in start + 1..=p {
                let v = &rows[k.saturating_sub(1) * n + j] * &factors[j - start - 1];
                let (right, next) = if k == 0 {
                    ((&grid[j + q] - &grid[0]) * &v, (&grid[0] - &grid[j]) * v)
                } else {
                    let d = v * q;
                    (-&d, d)
                };
                rows[k * n + j - 1] = left + right;
                left = next;
            }
            rows[k * n + p] = left;
        }
    }
    (rows, unit)
}

fn scaled_basis_jet(span: usize, u: f64, knots: &[f64], p: usize, du: usize) -> Vec<ScaledF64> {
    use ScaledF64 as S;
    let n = p + 1;
    let mut rows = vec![S::ZERO; (du + 1) * n];
    rows[p] = S::from_f64(1.0);
    let t = S::from_f64(u);
    for q in 1..=p {
        let start = p - q;
        for k in (0..=du.min(q)).rev() {
            let mut left = S::ZERO;
            for j in start + 1..=p {
                let i = span - p + j;
                let a = S::from_f64(knots[i]);
                let b = S::from_f64(knots[i + q]);
                let v = rows[k.saturating_sub(1) * n + j].div(b.sub(a));
                let (right, next) = if k == 0 {
                    (b.sub(t).mul(v), t.sub(a).mul(v))
                } else {
                    let d = S::from_f64(q as f64).mul(v);
                    (S::ZERO.sub(d), d)
                };
                rows[k * n + j - 1] = left.add(right);
                left = next;
            }
            rows[k * n + p] = left;
        }
    }
    rows
}

fn hodograph_band_scaled(
    knots: &[f64],
    degree: usize,
    order: usize,
    ncols: usize,
    live: &[Vec<bool>],
) -> Result<Vec<f64>, BasisError> {
    let mut prev = Vec::new();
    prev.try_reserve_exact(ncols)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    prev.resize(ncols, ScaledF64::from_f64(1.0));

    for k in 1..=order {
        let prev_width = k;
        let cur_rows = ncols - k;
        let cur_width = k + 1;
        let cur_len = cur_rows
            .checked_mul(cur_width)
            .ok_or(BasisError::InvalidRange {
                reason: "hodograph matrix size overflows usize",
            })?;
        let mut next = Vec::new();
        next.try_reserve_exact(cur_len)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        next.resize(cur_len, ScaledF64::ZERO);

        let tmp = (degree - k + 1) as f64;
        let live_row = &live[k - 1];
        for (i, &is_live) in live_row.iter().enumerate() {
            if !is_live {
                continue;
            }
            let u_lo = knots[i + k];
            let u_hi = knots[i + degree + 1];
            let d = u_hi - u_lo;
            let alpha = if d.is_finite() {
                ScaledF64::from_f64(tmp).div(ScaledF64::from_f64(d))
            } else {
                ScaledF64::from_f64(0.5 * tmp).div(ScaledF64::from_f64(0.5 * u_hi - 0.5 * u_lo))
            };
            let dst_off = i * cur_width;
            let p_lo_off = i * prev_width;
            let p_hi_off = (i + 1) * prev_width;
            for c in 0..cur_width {
                let next_coeff = if c == 0 {
                    ScaledF64::ZERO
                } else {
                    prev[p_hi_off + c - 1]
                };
                let prev_coeff = if c == k {
                    ScaledF64::ZERO
                } else {
                    prev[p_lo_off + c]
                };
                let diff = next_coeff.sub(prev_coeff);
                next[dst_off + c] = alpha.mul(diff);
            }
        }
        prev = next;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(prev.len())
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    for (index, &s) in prev.iter().enumerate() {
        let value = s.to_f64();
        if !value.is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "hodograph_matrix_csr",
                index,
                value,
            });
        }
        out.push(value);
    }
    Ok(out)
}

pub fn hodograph_matrix_csr(
    knots: &[f64],
    degree: usize,
    order: usize,
) -> Result<CsrMatrix, BasisError> {
    let min_knots =
        degree
            .checked_add(1)
            .and_then(|v| v.checked_mul(2))
            .ok_or(BasisError::InvalidRange {
                reason: "degree overflows knot vector length calculation",
            })?;
    if knots.len() < min_knots {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_knots,
            actual: knots.len(),
        });
    }
    if let Some((index, &value)) = knots.iter().enumerate().find(|(_, k)| !k.is_finite()) {
        return Err(BasisError::NonFiniteValue {
            context: "knots",
            index,
            value,
        });
    }
    for i in 1..knots.len() {
        if knots[i] < knots[i - 1] {
            return Err(BasisError::NonMonotonicKnotVector {
                index: i - 1,
                prev: knots[i - 1],
                next: knots[i],
            });
        }
    }

    let ncols = knots.len() - degree - 1;
    let u_min = knots[degree];
    let u_max = knots[ncols];
    if u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }

    if order > degree {
        return Err(BasisError::InvalidDerivativeOrder {
            order,
            min_order: 0,
            max_order: degree,
        });
    }

    if order == 0 {
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = Vec::new();
        data.try_reserve_exact(ncols)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        indices
            .try_reserve_exact(ncols)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        indptr
            .try_reserve_exact(ncols + 1)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        data.resize(ncols, 1.0);
        indices.extend(0..ncols);
        indptr.extend(0..=ncols);
        return Ok(CsrMatrix {
            data,
            indices,
            indptr,
            nrows: ncols,
            ncols,
        });
    }

    let mut live: Vec<Vec<bool>> = Vec::with_capacity(order);
    for k in 1..=order {
        let cur_rows = ncols - k;
        let mut row = Vec::new();
        row.try_reserve_exact(cur_rows)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        row.resize(cur_rows, false);
        live.push(row);
    }
    let last_rows = ncols - order;
    for i in 0..last_rows {
        live[order - 1][i] = knots[i + degree + 1] > knots[i + order];
    }
    for k in (1..order).rev() {
        let cur_rows = ncols - k;
        let next_rows = ncols - (k + 1);
        for i in 0..cur_rows {
            if knots[i + degree + 1] > knots[i + k] {
                let feeds_right = i < next_rows && live[k][i];
                let feeds_left = i > 0 && live[k][i - 1];
                live[k - 1][i] = feeds_right || feeds_left;
            }
        }
    }

    let mut prev: Vec<f64> = Vec::new();
    prev.try_reserve_exact(ncols)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    prev.resize(ncols, 1.0_f64);

    let mut needs_scaled = false;
    for k in 1..=order {
        let prev_width = k;
        let cur_rows = ncols - k;
        let cur_width = k + 1;
        let cur_len = cur_rows
            .checked_mul(cur_width)
            .ok_or(BasisError::InvalidRange {
                reason: "hodograph matrix size overflows usize",
            })?;
        let mut next: Vec<f64> = Vec::new();
        next.try_reserve_exact(cur_len)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        next.resize(cur_len, 0.0_f64);

        let tmp = (degree - k + 1) as f64;
        let live_row = &live[k - 1];
        for (i, &is_live) in live_row.iter().enumerate() {
            if !is_live {
                continue;
            }
            let u_lo = knots[i + k];
            let u_hi = knots[i + degree + 1];
            let alpha = safe_div_knot_span(tmp, u_lo, u_hi);
            let alpha_abs = alpha.abs();
            if !(1e-150..=1e150).contains(&alpha_abs) {
                needs_scaled = true;
                break;
            }
            let dst_off = i * cur_width;
            let p_lo_off = i * prev_width;
            let p_hi_off = (i + 1) * prev_width;
            for c in 0..cur_width {
                let next_coeff = if c == 0 { 0.0 } else { prev[p_hi_off + c - 1] };
                let prev_coeff = if c == k { 0.0 } else { prev[p_lo_off + c] };
                let diff = next_coeff - prev_coeff;
                if diff == 0.0 {
                    continue;
                }
                let val = alpha * diff;
                let va = val.abs();
                if !(1e-250..=1e250).contains(&va) {
                    needs_scaled = true;
                    break;
                }
                next[dst_off + c] = val;
            }
            if needs_scaled {
                break;
            }
        }
        if needs_scaled {
            break;
        }
        prev = next;
    }

    let data = if needs_scaled {
        hodograph_band_scaled(knots, degree, order, ncols, &live)?
    } else {
        prev
    };

    let nrows = ncols - order;
    let width = order + 1;
    let nnz = data.len();
    let mut indices = Vec::new();
    let mut indptr = Vec::new();
    indices
        .try_reserve_exact(nnz)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    indptr
        .try_reserve_exact(nrows + 1)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    indptr.push(0);
    for i in 0..nrows {
        for c in 0..width {
            indices.push(i + c);
        }
        indptr.push((i + 1) * width);
    }

    Ok(CsrMatrix {
        data,
        indices,
        indptr,
        nrows,
        ncols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_195_stationary_middle_basis_on_subnormal_span() {
        let width = f64::from_bits(1 << 44);
        let knots = [0.0, 0.0, 0.0, width, width, width];
        let mid = width * 0.5;
        for u in [mid, mid.next_down(), mid.next_up()] {
            let t = u / width;
            for order in [1, 2] {
                let ders = ders_one_basis_fun(2, &knots, 1, u, order).unwrap();
                assert_eq!(ders[0], 2.0 * t * (1.0 - t));
                assert_eq!(ders[1], (4.0 * (0.5 - t)) / width, "u={u:e}");
                if order == 2 {
                    assert_eq!(ders[2], f64::NEG_INFINITY);
                }
            }
        }
    }

    #[test]
    fn subnormal_midpoints_round_once_with_sign() {
        use ScaledF64 as S;
        let unit = f64::from_bits(1);
        for sign in [-1.0_f64, 1.0] {
            for n in [0.0_f64, 1.0, 2.0, (1_u64 << 52) as f64 - 1.0] {
                let mid = n + 0.5;
                let step = mid * 2.0_f64.powi(-60);
                for (offset, want) in [(-step, n), (0., mid.round_ties_even()), (step, n + 1.)] {
                    let x = S::from_f64(sign * mid).add(S::from_f64(sign * offset));
                    let result = x.mul(S::from_f64(unit)).to_f64();
                    assert_eq!(result.to_bits(), (sign * want * unit).to_bits());
                }
            }
        }
    }

    #[test]
    fn test_find_span_clamped_cubic() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 3, 0.0, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.25, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 0.75, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 1.0, &knots).unwrap(), 4);

        for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                find_span_unchecked(4, 3, u, &knots),
                find_span(4, 3, u, &knots).unwrap()
            );
        }
    }

    #[test]
    fn test_find_span_repeated_internal_knot_and_side_and_mult() {
        let knots = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 2, 0.0, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.4999, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 2, 1.0, &knots).unwrap(), 4);

        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Right).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Right).unwrap(), 4);
        assert_eq!(find_span_side(4, 2, 0.25, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 1.0, &knots, Side::Left).unwrap(), 4);

        assert_eq!(find_span_mult(4, 2, 0.0, &knots).unwrap(), (2, 3));
        assert_eq!(find_span_mult(4, 2, 0.25, &knots).unwrap(), (2, 0));
        assert_eq!(find_span_mult(4, 2, 0.5, &knots).unwrap(), (4, 2));
        assert_eq!(find_span_mult(4, 2, 1.0, &knots).unwrap(), (4, 3));
    }

    #[test]
    fn test_basis_workspace_parity_and_csc_transpose() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let n = knots.len() - p - 2;
        let mut ws = BasisWorkspace::with_max_order(&knots, p, 3).unwrap();
        assert_eq!(ws.degree(), p);
        assert_eq!(ws.max_order(), 3);
        assert_eq!(ws.knots(), &knots);

        let mut b_out = [0.0; 4];
        let mut d_out = [0.0; 16];
        for step in 0..=20 {
            let u = step as f64 / 20.0;
            let span = find_span(n, p, u, &knots).unwrap();
            ws.basis_funs_into(span, u, &mut b_out).unwrap();
            let b_ref = basis_funs(span, u, p, &knots).unwrap();
            for j in 0..=p {
                assert_eq!(b_out[j].to_bits(), b_ref[j].to_bits());
            }

            ws.ders_basis_funs_into(span, u, 3, &mut d_out).unwrap();
            let d_ref = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            for idx in 0..d_ref.len() {
                assert_eq!(d_out[idx].to_bits(), d_ref[idx].to_bits());
            }
        }

        let params: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
        let csr = basis_matrix_csr(&knots, p, &params, 0).unwrap();
        let (data, indices, indptr) = csr.as_csr_slices();
        assert_eq!(data.len(), indices.len());
        assert_eq!(indptr.len(), csr.nrows + 1);

        let mut col_ptrs = vec![0usize; csr.ncols + 1];
        let mut row_indices = vec![0usize; data.len()];
        let mut values = vec![0.0_f64; data.len()];
        csr.write_csc_into(&mut col_ptrs, &mut row_indices, &mut values)
            .unwrap();

        let mut dense_csr = vec![0.0; csr.nrows * csr.ncols];
        for row in 0..csr.nrows {
            for idx in indptr[row]..indptr[row + 1] {
                dense_csr[row * csr.ncols + indices[idx]] += data[idx];
            }
        }
        let mut dense_csc = vec![0.0; csr.nrows * csr.ncols];
        for col in 0..csr.ncols {
            for idx in col_ptrs[col]..col_ptrs[col + 1] {
                dense_csc[row_indices[idx] * csr.ncols + col] += values[idx];
            }
        }
        assert_eq!(dense_csr, dense_csc);
    }

    #[test]
    fn test_basis_funs_partition_of_unity_and_exact_values() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();
        assert_eq!(span, 4);

        let n = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert!((n[0] - 0.125).abs() < 1e-14);
        assert!((n[1] - 0.75).abs() < 1e-14);
        assert!((n[2] - 0.125).abs() < 1e-14);
        let sum: f64 = n.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_all_basis_funs_matches_basis_funs_per_degree() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let span = find_span(7, p, 2.5, &knots).unwrap();
        let tbl = all_basis_funs(span, 2.5, p, &knots).unwrap();
        let stride = p + 1;

        for j in 0..=p {
            let expected = basis_funs(span, 2.5, j, &knots).unwrap();
            let mut sum = 0.0;
            for r in 0..=j {
                let val = tbl[r * stride + j];
                assert!((val - expected[r]).abs() < 1e-15);
                assert!(val >= 0.0);
                sum += val;
            }
            assert!((sum - 1.0).abs() < 1e-14);
            for r in (j + 1)..=p {
                assert_eq!(tbl[r * stride + j], 0.0);
            }
        }
    }

    #[test]
    fn test_one_basis_fun_and_ders_one_basis_fun_parity() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let n = knots.len() - p - 2;

        for &u in &[0.0, 0.5, 2.5, 4.0, 4.5] {
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let ders_all = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;

            for i in 0..=n {
                let v = one_basis_fun(p, &knots, i, u).unwrap();
                let dv = ders_one_basis_fun(p, &knots, i, u, 3).unwrap();
                if i + p >= span && i <= span {
                    let j = i + p - span;
                    assert!((v - bf[j]).abs() < 1e-14, "u={u}, i={i}");
                    for k in 0..=3 {
                        assert!(
                            (dv[k] - ders_all[k * stride + j]).abs() < 1e-14,
                            "u={u}, i={i}, k={k}"
                        );
                    }
                } else {
                    assert_eq!(v, 0.0);
                    assert_eq!(dv, vec![0.0; 4]);
                }
            }
        }
    }

    #[test]
    fn test_hodograph_matrix_csr_exact_properties() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let ncols = knots.len() - p - 1;

        let d0 = hodograph_matrix_csr(&knots, p, 0).unwrap();
        assert_eq!(d0.nrows, ncols);
        assert_eq!(d0.ncols, ncols);
        assert_eq!(d0.data, vec![1.0; ncols]);

        let ctrl: Vec<f64> = (0..ncols)
            .map(|i| (i as f64 * 0.7).sin() + 0.3 * (i as f64))
            .collect();

        for order in 1..=p {
            let dk = hodograph_matrix_csr(&knots, p, order).unwrap();
            let mut pk = vec![0.0; dk.nrows];
            for (row, pk_row) in pk.iter_mut().enumerate() {
                let s = dk.indptr[row];
                let e = dk.indptr[row + 1];
                for idx in s..e {
                    *pk_row += dk.data[idx] * ctrl[dk.indices[idx]];
                }
            }

            let dk_knots = &knots[order..knots.len() - order];
            let deg_k = p - order;
            let n_k = dk.nrows - 1;
            let mut left = vec![0.0; deg_k + 1];
            let mut right = vec![0.0; deg_k + 1];
            let mut basis_k = vec![0.0; deg_k + 1];

            for &u in &[0.05, 0.25, 0.6, 0.92] {
                let span = find_span(ncols - 1, p, u, &knots).unwrap();
                let ders = ders_basis_funs(span, u, p, order, &knots).unwrap();
                let mut ref_val = 0.0;
                for j in 0..=p {
                    ref_val += ders[order * (p + 1) + j] * ctrl[span - p + j];
                }

                let span_k = find_span(n_k, deg_k, u, dk_knots).unwrap();
                basis_funs_into(
                    span_k,
                    u,
                    deg_k,
                    dk_knots,
                    &mut basis_k,
                    &mut left,
                    &mut right,
                )
                .unwrap();
                let mut got_val = 0.0;
                for j in 0..=deg_k {
                    got_val += basis_k[j] * pk[span_k - deg_k + j];
                }
                let scale = ref_val.abs().max(1.0);
                assert!((got_val - ref_val).abs() <= 1e-12 * scale);
            }
        }
    }

    #[test]
    fn test_ders_one_basis_fun_right_endpoint_and_full_parity() {
        let eps = f64::EPSILON;
        let k_quad = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let d2 = ders_one_basis_fun(2, &k_quad, 2, 1.0, 2).unwrap();
        assert!((d2[0] - 1.0).abs() <= 16.0 * eps);
        assert!((d2[1] - 2.0).abs() <= 16.0 * eps);
        assert!((d2[2] - 2.0).abs() <= 16.0 * eps);
        assert!((one_basis_fun(2, &k_quad, 2, 1.0).unwrap() - 1.0).abs() <= 16.0 * eps);

        let d1 = ders_one_basis_fun(2, &k_quad, 1, 1.0, 2).unwrap();
        assert!(d1[0].abs() <= 16.0 * eps);
        assert!((d1[1] + 2.0).abs() <= 16.0 * eps);
        assert!((d1[2] + 4.0).abs() <= 16.0 * eps);

        let d0 = ders_one_basis_fun(2, &k_quad, 0, 1.0, 2).unwrap();
        assert!(d0[0].abs() <= 16.0 * eps);
        assert!(d0[1].abs() <= 16.0 * eps);
        assert!((d0[2] - 2.0).abs() <= 16.0 * eps);

        for p in 1..=4 {
            let num_ctrlpts = p + 4;
            let clamped = crate::knot::generate_uniform(p, num_ctrlpts).unwrap();
            let open = crate::knot::generate_periodic(p, num_ctrlpts).unwrap();
            let mut nonunif = vec![0.0; p + 1];
            nonunif.push(0.2);
            nonunif.push(0.55);
            if p >= 2 {
                nonunif.push(0.55);
            } else {
                nonunif.push(0.75);
            }
            nonunif.extend(std::iter::repeat_n(1.0, p + 1));

            for knots in [clamped, open, nonunif] {
                let n = knots.len() - p - 2;
                let u_min = knots[p];
                let u_max = knots[n + 1];
                let order = p + 1;
                let stride = p + 1;
                let test_us = [
                    u_min,
                    u_min + 0.17 * (u_max - u_min),
                    u_min + 0.5 * (u_max - u_min),
                    u_min + 0.83 * (u_max - u_min),
                    u_max,
                ];
                for &u in &test_us {
                    let span = find_span(n, p, u, &knots).unwrap();
                    let bf = basis_funs(span, u, p, &knots).unwrap();
                    let ders_all = ders_basis_funs(span, u, p, order, &knots).unwrap();
                    for i in 0..=n {
                        let v = one_basis_fun(p, &knots, i, u).unwrap();
                        let dv = ders_one_basis_fun(p, &knots, i, u, order).unwrap();
                        if i + p >= span && i <= span {
                            let j = i + p - span;
                            assert!(
                                (v - bf[j]).abs() <= 1e-13,
                                "p={p} u={u} i={i}: one={v} vs bf={}",
                                bf[j]
                            );
                            for k in 0..=order {
                                let expected = ders_all[k * stride + j];
                                let scale = expected.abs().max(1.0);
                                assert!(
                                    (dv[k] - expected).abs() <= 1e-12 * scale,
                                    "p={p} u={u} i={i} k={k}: one={} vs all={expected}",
                                    dv[k]
                                );
                            }
                        } else {
                            assert_eq!(v, 0.0, "p={p} u={u} i={i}: expected 0");
                            assert_eq!(dv, vec![0.0; order + 1], "p={p} u={u} i={i}: expected 0");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_checked_usize_overflow_zero_panic() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut buf = [0.0; 16];
        let mut left = [0.0; 16];
        let mut right = [0.0; 16];

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert!(matches!(
                basis_funs(usize::MAX, 0.0, 2, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                basis_funs(2, 0.0, usize::MAX, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                basis_funs_into(usize::MAX, 0.0, 2, &knots, &mut buf, &mut left, &mut right),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                basis_funs_into(2, 0.0, usize::MAX, &knots, &mut buf, &mut left, &mut right),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                all_basis_funs(usize::MAX, 0.0, 2, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                all_basis_funs(2, 0.0, usize::MAX, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                all_basis_funs_into(usize::MAX, 0.0, 2, &knots, &mut buf, &mut left, &mut right),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                all_basis_funs_into(2, 0.0, usize::MAX, &knots, &mut buf, &mut left, &mut right),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ders_basis_funs(usize::MAX, 0.0, 2, 2, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ders_basis_funs(2, 0.0, usize::MAX, 2, &knots),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ders_basis_funs(2, 0.0, 2, usize::MAX, &knots),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                ders_basis_funs_into(usize::MAX, 0.0, 2, 2, &knots, &mut buf),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ders_basis_funs_into(2, 0.0, usize::MAX, 2, &knots, &mut buf),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ders_basis_funs_into(2, 0.0, 2, usize::MAX, &knots, &mut buf),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                one_basis_fun(usize::MAX, &knots, 0, 0.5),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                one_basis_fun(2, &knots, usize::MAX, 0.5),
                Err(BasisError::InvalidBasisIndex { .. })
            ));
            assert!(matches!(
                ders_one_basis_fun(usize::MAX, &knots, 0, 0.5, 2),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                ders_one_basis_fun(2, &knots, usize::MAX, 0.5, 2),
                Err(BasisError::InvalidBasisIndex { .. })
            ));
            assert!(matches!(
                ders_one_basis_fun(2, &knots, 0, 0.5, usize::MAX),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                basis_matrix_csr(&knots, usize::MAX, &[0.5], 0),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                hodograph_matrix_csr(&knots, usize::MAX, 0),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                find_span(usize::MAX, 2, 0.5, &knots),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                find_span(2, usize::MAX, 0.5, &knots),
                Err(BasisError::InvalidRange { .. })
            ));
            assert!(matches!(
                BasisWorkspace::new(&knots, usize::MAX),
                Err(BasisError::InvalidDerivativeOrder { .. })
            ));
            assert!(matches!(
                BasisWorkspace::with_max_order(&knots, usize::MAX, 2),
                Err(BasisError::InvalidRange { .. })
            ));
            let mut ws = BasisWorkspace::new(&knots, 2).unwrap();
            assert!(matches!(
                ws.basis_funs_into(usize::MAX, 0.5, &mut buf),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ws.ders_basis_funs_into(usize::MAX, 0.5, 2, &mut buf),
                Err(BasisError::InvalidSpan { .. })
            ));
            assert!(matches!(
                ws.ders_basis_funs_into(2, 0.5, usize::MAX, &mut buf),
                Err(BasisError::InvalidDerivativeOrder { .. })
            ));
        }));
        assert!(res.is_ok(), "unexpected panic on usize::MAX inputs");
    }

    #[test]
    fn test_write_csc_into_malformed_csr_zero_panic_and_no_mutation() {
        let cases = [
            CsrMatrix {
                data: vec![1.0],
                indices: vec![0],
                indptr: vec![0, usize::MAX],
                nrows: 1,
                ncols: 1,
            },
            CsrMatrix {
                data: vec![1.0],
                indices: vec![0],
                indptr: vec![1, 1],
                nrows: 1,
                ncols: 1,
            },
            CsrMatrix {
                data: vec![1.0, 2.0],
                indices: vec![0, 1],
                indptr: vec![0, 2, 1],
                nrows: 2,
                ncols: 2,
            },
            CsrMatrix {
                data: vec![1.0, 2.0],
                indices: vec![0, 1],
                indptr: vec![0, 1, 1],
                nrows: 2,
                ncols: 2,
            },
            CsrMatrix {
                data: vec![1.0],
                indices: vec![2],
                indptr: vec![0, 1],
                nrows: 1,
                ncols: 2,
            },
            CsrMatrix {
                data: vec![1.0, 2.0],
                indices: vec![0],
                indptr: vec![0, 2],
                nrows: 1,
                ncols: 2,
            },
            CsrMatrix {
                data: vec![1.0],
                indices: vec![0],
                indptr: vec![0, 1],
                nrows: usize::MAX,
                ncols: 1,
            },
            CsrMatrix {
                data: vec![1.0],
                indices: vec![0],
                indptr: vec![0, 1],
                nrows: 1,
                ncols: usize::MAX,
            },
        ];

        let res = std::panic::catch_unwind(|| {
            for csr in &cases {
                let mut col_ptrs = [99usize; 4];
                let mut row_indices = [88usize; 4];
                let mut values = [77.0_f64; 4];
                assert!(matches!(
                    csr.write_csc_into(&mut col_ptrs, &mut row_indices, &mut values),
                    Err(BasisError::InvalidRange { .. })
                ));
                assert_eq!(col_ptrs, [99usize; 4]);
                assert_eq!(row_indices, [88usize; 4]);
                assert_eq!(values, [77.0_f64; 4]);
            }

            let valid = CsrMatrix {
                data: vec![1.0, 2.0],
                indices: vec![0, 1],
                indptr: vec![0, 1, 2],
                nrows: 2,
                ncols: 2,
            };
            let mut small_ptrs = [99usize; 2];
            let mut rows = [88usize; 2];
            let mut vals = [77.0_f64; 2];
            assert!(matches!(
                valid.write_csc_into(&mut small_ptrs, &mut rows, &mut vals),
                Err(BasisError::OutputBufferMismatch {
                    expected: 3,
                    actual: 2
                })
            ));
            assert_eq!(small_ptrs, [99usize; 2]);
            assert_eq!(rows, [88usize; 2]);
            assert_eq!(vals, [77.0_f64; 2]);
        });
        assert!(res.is_ok(), "unexpected panic on malformed CsrMatrix");
    }
}
