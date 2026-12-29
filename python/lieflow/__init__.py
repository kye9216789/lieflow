from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lieflow._core import (
    BasisError,
    DomainError,
    LieError,
    NumericalOverflowError,
    SingularityError,
    eval_se3_jets,
    eval_se3_jets_from_tangent,
    eval_so3_jets,
    eval_so3_jets_from_tangent,
    jvp_se3_jets_from_tangent,
    jvp_so3_jets_from_tangent,
    se3_exp,
    se3_jet_jacobian_csr,
    se3_log,
    se3_rplus,
    se3_to_matrix,
    so3_exp,
    so3_jet_jacobian_csr,
    so3_log,
    so3_rplus,
    so3_to_matrix,
    uniform_clamped_knots,
    uniform_open_knots,
    vjp_se3_jets_from_tangent,
    vjp_so3_jets_from_tangent,
)


def _as_f64_c_array(values: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr


def _copy_readonly_f64(values: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(values, dtype=np.float64, order="C", copy=True)
    arr.flags.writeable = False
    return arr


class SO3Spline:
    def __init__(self, degree: int, knots: ArrayLike, control_poses: ArrayLike) -> None:
        self._degree = int(degree)
        self._knots = _copy_readonly_f64(knots)
        self._control_poses = _copy_readonly_f64(control_poses)
        if self._knots.ndim != 1 or self._control_poses.ndim != 2:
            raise DomainError("knots must be 1D and control_poses must be 2D (N, 4)")
        probe = np.empty(0, dtype=np.float64)
        eval_so3_jets(self._degree, self._knots, self._control_poses, probe, 0)
        self._domain = (
            float(self._knots[self._degree]),
            float(self._knots[self._control_poses.shape[0]]),
        )

    @classmethod
    def uniform_clamped(cls, degree: int, control_poses: ArrayLike) -> SO3Spline:
        ctrl = _as_f64_c_array(control_poses)
        if ctrl.ndim != 2:
            raise DomainError(f"control_poses must be 2D (N, 4), got shape {ctrl.shape}")
        knots = uniform_clamped_knots(int(degree), int(ctrl.shape[0]))
        return cls(degree, knots, ctrl)

    @classmethod
    def uniform_open(
        cls,
        degree: int,
        control_poses: ArrayLike,
        dt: float = 1.0,
        t0: float = 0.0,
    ) -> SO3Spline:
        ctrl = _as_f64_c_array(control_poses)
        if ctrl.ndim != 2:
            raise DomainError(f"control_poses must be 2D (N, 4), got shape {ctrl.shape}")
        knots = uniform_open_knots(int(degree), int(ctrl.shape[0]), float(dt), float(t0))
        return cls(degree, knots, ctrl)

    @property
    def degree(self) -> int:
        return self._degree

    @property
    def knots(self) -> NDArray[np.float64]:
        return self._knots

    @property
    def control_poses(self) -> NDArray[np.float64]:
        return self._control_poses

    @property
    def num_control_poses(self) -> int:
        return int(self._control_poses.shape[0])

    @property
    def domain(self) -> tuple[float, float]:
        return self._domain

    def eval(self, params: ArrayLike) -> NDArray[np.float64]:
        q, _, _, _, _ = self.eval_jets(params, max_order=0)
        return q

    def eval_jets(
        self,
        params: ArrayLike,
        max_order: int = 3,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        u = _as_f64_c_array(params)
        return eval_so3_jets(self._degree, self._knots, self._control_poses, u, int(max_order))

    def jet_jacobian_csr(
        self,
        params: ArrayLike,
        order: int = 0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        u = _as_f64_c_array(params)
        return so3_jet_jacobian_csr(self._degree, self._knots, self._control_poses, u, int(order))

    def pose_jacobian_csr(
        self,
        params: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        return self.jet_jacobian_csr(params, order=0)


class SE3Spline:
    def __init__(self, degree: int, knots: ArrayLike, control_poses: ArrayLike) -> None:
        self._degree = int(degree)
        self._knots = _copy_readonly_f64(knots)
        self._control_poses = _copy_readonly_f64(control_poses)
        if self._knots.ndim != 1 or self._control_poses.ndim != 2:
            raise DomainError("knots must be 1D and control_poses must be 2D (N, 7)")
        probe = np.empty(0, dtype=np.float64)
        eval_se3_jets(self._degree, self._knots, self._control_poses, probe, 0)
        self._domain = (
            float(self._knots[self._degree]),
            float(self._knots[self._control_poses.shape[0]]),
        )

    @classmethod
    def uniform_clamped(cls, degree: int, control_poses: ArrayLike) -> SE3Spline:
        ctrl = _as_f64_c_array(control_poses)
        if ctrl.ndim != 2:
            raise DomainError(f"control_poses must be 2D (N, 7), got shape {ctrl.shape}")
        knots = uniform_clamped_knots(int(degree), int(ctrl.shape[0]))
        return cls(degree, knots, ctrl)

    @classmethod
    def uniform_open(
        cls,
        degree: int,
        control_poses: ArrayLike,
        dt: float = 1.0,
        t0: float = 0.0,
    ) -> SE3Spline:
        ctrl = _as_f64_c_array(control_poses)
        if ctrl.ndim != 2:
            raise DomainError(f"control_poses must be 2D (N, 7), got shape {ctrl.shape}")
        knots = uniform_open_knots(int(degree), int(ctrl.shape[0]), float(dt), float(t0))
        return cls(degree, knots, ctrl)

    @property
    def degree(self) -> int:
        return self._degree

    @property
    def knots(self) -> NDArray[np.float64]:
        return self._knots

    @property
    def control_poses(self) -> NDArray[np.float64]:
        return self._control_poses

    @property
    def num_control_poses(self) -> int:
        return int(self._control_poses.shape[0])

    @property
    def domain(self) -> tuple[float, float]:
        return self._domain

    def eval(self, params: ArrayLike) -> NDArray[np.float64]:
        qt, _, _, _, _, _ = self.eval_jets(params, max_order=0)
        return qt

    def eval_jets(
        self,
        params: ArrayLike,
        max_order: int = 3,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        u = _as_f64_c_array(params)
        return eval_se3_jets(self._degree, self._knots, self._control_poses, u, int(max_order))

    def jet_jacobian_csr(
        self,
        params: ArrayLike,
        order: int = 0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        u = _as_f64_c_array(params)
        return se3_jet_jacobian_csr(self._degree, self._knots, self._control_poses, u, int(order))

    def pose_jacobian_csr(
        self,
        params: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        return self.jet_jacobian_csr(params, order=0)


__all__ = [
    "BasisError",
    "DomainError",
    "LieError",
    "NumericalOverflowError",
    "SE3Spline",
    "SO3Spline",
    "SingularityError",
    "eval_se3_jets",
    "eval_se3_jets_from_tangent",
    "eval_so3_jets",
    "eval_so3_jets_from_tangent",
    "jvp_se3_jets_from_tangent",
    "jvp_so3_jets_from_tangent",
    "se3_exp",
    "se3_jet_jacobian_csr",
    "se3_log",
    "se3_rplus",
    "se3_to_matrix",
    "so3_exp",
    "so3_jet_jacobian_csr",
    "so3_log",
    "so3_rplus",
    "so3_to_matrix",
    "uniform_clamped_knots",
    "uniform_open_knots",
    "vjp_se3_jets_from_tangent",
    "vjp_so3_jets_from_tangent",
]
