use crate::error::LieError;
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::spline::cumulative::{SplineWorkspace, MAX_CUM_DERIV_ORDER};

#[derive(Debug, Clone, Copy)]
pub(crate) struct SO3StepTape {
    pub(crate) a_pose: SO3,
    pub(crate) a_vec: [f64; 3],
    pub(crate) b_vec: [f64; 3],
    pub(crate) da_vec: [f64; 3],
    pub(crate) c_vec: [f64; 3],
}

impl Default for SO3StepTape {
    fn default() -> Self {
        Self {
            a_pose: SO3::identity(),
            a_vec: [0.0; 3],
            b_vec: [0.0; 3],
            da_vec: [0.0; 3],
            c_vec: [0.0; 3],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SO3StepJacs {
    pub(crate) jr_scaled: [[f64; 3]; 3],
    pub(crate) jr_inv: [[f64; 3]; 3],
    pub(crate) jl_inv: [[f64; 3]; 3],
}

impl Default for SO3StepJacs {
    fn default() -> Self {
        Self {
            jr_scaled: [[0.0; 3]; 3],
            jr_inv: [[0.0; 3]; 3],
            jl_inv: [[0.0; 3]; 3],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SE3StepTape {
    pub(crate) a_pose: SE3,
    pub(crate) a_vec: [f64; 6],
    pub(crate) b_vec: [f64; 6],
    pub(crate) da_vec: [f64; 6],
    pub(crate) c_vec: [f64; 6],
}

impl Default for SE3StepTape {
    fn default() -> Self {
        Self {
            a_pose: SE3::identity(),
            a_vec: [0.0; 6],
            b_vec: [0.0; 6],
            da_vec: [0.0; 6],
            c_vec: [0.0; 6],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SE3StepJacs {
    pub(crate) jr_scaled: [[f64; 6]; 6],
    pub(crate) jr_inv: [[f64; 6]; 6],
    pub(crate) jl_inv: [[f64; 6]; 6],
}

impl Default for SE3StepJacs {
    fn default() -> Self {
        Self {
            jr_scaled: [[0.0; 6]; 6],
            jr_inv: [[0.0; 6]; 6],
            jl_inv: [[0.0; 6]; 6],
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiffWorkspace<'a> {
    pub(crate) spline_ws: SplineWorkspace<'a>,
    pub(crate) so3_tape: Vec<SO3StepTape>,
    pub(crate) so3_jacs: Vec<SO3StepJacs>,
    pub(crate) bar_eta_so3: Vec<[f64; 3]>,
    pub(crate) jac_so3: Vec<[[f64; 3]; 3]>,
    pub(crate) batch_bar_so3: Vec<[f64; 3]>,
    pub(crate) se3_tape: Vec<SE3StepTape>,
    pub(crate) se3_jacs: Vec<SE3StepJacs>,
    pub(crate) bar_eta_se3: Vec<[f64; 6]>,
    pub(crate) jac_se3: Vec<[[f64; 6]; 6]>,
    pub(crate) batch_bar_se3: Vec<[f64; 6]>,
    pub(crate) split_active: Vec<[f64; 6]>,
}

impl<'a> DiffWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, LieError> {
        let spline_ws = SplineWorkspace::with_max_order_inner(knots, degree, MAX_CUM_DERIV_ORDER)?;
        let stride = degree + 1;
        let num_ctrl = knots.len() - degree - 1;
        Ok(Self {
            spline_ws,
            so3_tape: vec![SO3StepTape::default(); degree],
            so3_jacs: vec![SO3StepJacs::default(); degree],
            bar_eta_so3: vec![[0.0; 3]; stride],
            jac_so3: vec![[[0.0; 3]; 3]; stride],
            batch_bar_so3: vec![[0.0; 3]; num_ctrl],
            se3_tape: vec![SE3StepTape::default(); degree],
            se3_jacs: vec![SE3StepJacs::default(); degree],
            bar_eta_se3: vec![[0.0; 6]; stride],
            jac_se3: vec![[[0.0; 6]; 6]; stride],
            batch_bar_se3: vec![[0.0; 6]; num_ctrl],
            split_active: vec![[0.; 6]; stride],
        })
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.spline_ws.degree()
    }

    #[inline]
    pub fn knots(&self) -> &'a [f64] {
        self.spline_ws.knots()
    }

    #[inline]
    pub(crate) fn matches(&self, degree: usize, knots: &[f64]) -> bool {
        self.spline_ws.matches(degree, knots)
    }

    #[inline]
    pub(crate) fn prepare_cum(
        &mut self,
        span: usize,
        u: f64,
        cum_order: usize,
    ) -> Result<(), LieError> {
        let _ = self.spline_ws.eval_cumulative(span, u, cum_order)?;
        Ok(())
    }
}
