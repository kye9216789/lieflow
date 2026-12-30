mod split;
pub use split::SplitSE3Spline;
pub(crate) mod cumulative;
pub(crate) mod se3_spline;
pub(crate) mod so3_spline;
#[cfg(test)]
mod tests;

pub use cumulative::SplineWorkspace;
pub use se3_spline::{SE3Jet, SE3Spline};
pub use so3_spline::{SO3Jet, SO3Spline};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TwistFrame {
    #[default]
    Body,
    Spatial,
    World,
}

impl SO3Jet {
    pub fn world_vel(&self) -> [f64; 3] {
        self.spatial_vel()
    }
    pub fn world_acc(&self) -> [f64; 3] {
        self.spatial_acc()
    }
    pub fn world_jerk(&self) -> [f64; 3] {
        self.spatial_jerk()
    }
}

impl SE3Jet {
    fn rotated(&self, x: [f64; 6]) -> [f64; 6] {
        let r = self.pose.rotation();
        let [a, b, c] = r.act(&[x[0], x[1], x[2]]);
        let [d, e, f] = r.act(&[x[3], x[4], x[5]]);
        [a, b, c, d, e, f]
    }
    pub fn world_vel(&self) -> [f64; 6] {
        self.rotated(self.vel)
    }
    pub fn world_acc(&self) -> [f64; 6] {
        let [a, b, c, d, e, f] = self.vel;
        let cross = crate::SO3::lie_bracket(&[d, e, f], &[a, b, c]);
        let mut x = self.acc;
        for i in 0..3 {
            x[i] += cross[i]
        }
        self.rotated(x)
    }
    pub fn world_jerk(&self) -> [f64; 6] {
        let [a, b, c, d, e, f] = self.vel;
        let [g, h, i, j, k, l] = self.acc;
        let v = [a, b, c];
        let w = [d, e, f];
        let dw = [j, k, l];
        let cross = crate::SO3::lie_bracket;
        let av = cross(&dw, &v);
        let wa = cross(&w, &[g, h, i]);
        let wv = cross(&w, &cross(&w, &v));
        let ww = cross(&w, &dw);
        let mut x = self.jerk;
        for n in 0..3 {
            x[n] += av[n] + 2. * wa[n] + wv[n];
            x[n + 3] += ww[n]
        }
        self.rotated(x)
    }
}

impl TwistFrame {
    pub fn so3(self, jet: &SO3Jet) -> [[f64; 3]; 3] {
        match self {
            Self::Body => [jet.vel, jet.acc, jet.jerk],
            Self::Spatial | Self::World => {
                [jet.spatial_vel(), jet.spatial_acc(), jet.spatial_jerk()]
            }
        }
    }
    pub fn se3(self, jet: &SE3Jet) -> [[f64; 6]; 3] {
        match self {
            Self::Body => [jet.vel, jet.acc, jet.jerk],
            Self::Spatial => [jet.spatial_vel(), jet.spatial_acc(), jet.spatial_jerk()],
            Self::World => [jet.world_vel(), jet.world_acc(), jet.world_jerk()],
        }
    }
}

impl SO3Jet {
    pub fn in_frame(mut self, frame: TwistFrame, order: usize) -> Result<Self, crate::LieError> {
        cumulative::validate_order(order)?;
        let mut rows = frame.so3(&self);
        rows[order..].fill([0.; 3]);
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err(crate::LieError::NumericalOverflow);
        }
        [self.vel, self.acc, self.jerk] = rows;
        Ok(self)
    }
}

impl SE3Jet {
    pub fn in_frame(mut self, frame: TwistFrame, order: usize) -> Result<Self, crate::LieError> {
        cumulative::validate_order(order)?;
        let mut rows = frame.se3(&self);
        rows[order..].fill([0.; 6]);
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err(crate::LieError::NumericalOverflow);
        }
        [self.vel, self.acc, self.jerk] = rows;
        Ok(self)
    }
}
