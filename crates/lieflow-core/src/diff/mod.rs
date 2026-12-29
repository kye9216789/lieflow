pub(crate) mod la;
pub(crate) mod se3_diff;
pub(crate) mod so3_diff;
mod split;
pub(crate) mod workspace;

#[cfg(test)]
mod tests;

pub use workspace::DiffWorkspace;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SO3JetTangent {
    pub pose: [f64; 3],
    pub vel: [f64; 3],
    pub acc: [f64; 3],
    pub jerk: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SO3JetCotangent {
    pub pose: [f64; 3],
    pub vel: [f64; 3],
    pub acc: [f64; 3],
    pub jerk: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SE3JetTangent {
    pub pose: [f64; 6],
    pub vel: [f64; 6],
    pub acc: [f64; 6],
    pub jerk: [f64; 6],
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SE3JetCotangent {
    pub pose: [f64; 6],
    pub vel: [f64; 6],
    pub acc: [f64; 6],
    pub jerk: [f64; 6],
}
