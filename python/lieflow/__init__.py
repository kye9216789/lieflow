from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Generic, NamedTuple, TypeVar

from lieflow import _core, _jets as jets
from lieflow._jets import (
    ChronoPathSE3Jets,
    ChronoPathSE3JetsFull,
    ChronoPathSE3JetsWithJerk,
    ChronoPathSE3JetsWithQuat,
    SO3Jets3,
    SE3Jets3,
    SO3PoseJets,
    SE3PoseJets,
)
import numpy as np
from numpy.typing import ArrayLike, NDArray

from lieflow._core import (
    __version__,
    BasisError,
    DomainError,
    LieError,
    LieFlowError,
    ConvergenceError,
    NumericalOverflowError,
    SingularityError,
    eval_se3_jets,
    eval_se3_jets_from_tangent,
    eval_so3_jets,
    eval_so3_jets_from_tangent,
    fit_batch as _fit_batch,
    fit_se3_lsq as _core_fit_se3_lsq,
    fit_so3_lsq as _core_fit_so3_lsq,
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
    so3_from_matrix,
    uniform_clamped_knots,
    uniform_open_knots,
    vjp_se3_jets_from_tangent,
    vjp_so3_jets_from_tangent,
)

SplineT = TypeVar("SplineT", "SO3Spline", "SE3Spline")


@dataclass(frozen=True)
class FitResult(Generic[SplineT]):
    spline: SplineT
    iterations: int
    initial_cost: float
    final_cost: float
    max_residual_norm: float
    grad_norm: float
    converged: bool


def _as_f64_c_array(values: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64, order="C")


def _copy_readonly_f64(values: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(values, dtype=np.float64, order="C", copy=True)
    arr.flags.writeable = False
    return arr


def _contiguous_inputs(fn):
    def normalize(value):
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            return _as_f64_c_array(value)
        return value

    @wraps(fn)
    def call(*args, **kwargs):
        return fn(
            *(normalize(x) for x in args),
            **{k: normalize(v) for k, v in kwargs.items()},
        )

    return call


eval_se3_jets = _contiguous_inputs(eval_se3_jets)
eval_se3_jets_from_tangent = _contiguous_inputs(eval_se3_jets_from_tangent)
eval_so3_jets = _contiguous_inputs(eval_so3_jets)
eval_so3_jets_from_tangent = _contiguous_inputs(eval_so3_jets_from_tangent)
jvp_se3_jets_from_tangent = _contiguous_inputs(jvp_se3_jets_from_tangent)
jvp_so3_jets_from_tangent = _contiguous_inputs(jvp_so3_jets_from_tangent)
se3_exp = _contiguous_inputs(se3_exp)
se3_jet_jacobian_csr = _contiguous_inputs(se3_jet_jacobian_csr)
se3_log = _contiguous_inputs(se3_log)
se3_rplus = _contiguous_inputs(se3_rplus)
se3_to_matrix = _contiguous_inputs(se3_to_matrix)
so3_exp = _contiguous_inputs(so3_exp)
so3_jet_jacobian_csr = _contiguous_inputs(so3_jet_jacobian_csr)
so3_log = _contiguous_inputs(so3_log)
so3_rplus = _contiguous_inputs(so3_rplus)
so3_to_matrix = _contiguous_inputs(so3_to_matrix)
so3_from_matrix = _contiguous_inputs(so3_from_matrix)
vjp_se3_jets_from_tangent = _contiguous_inputs(vjp_se3_jets_from_tangent)
vjp_so3_jets_from_tangent = _contiguous_inputs(vjp_so3_jets_from_tangent)


class BatchFitResult(NamedTuple):
    ctrl_poses: NDArray[np.float64]
    knots: NDArray[np.float64]
    converged: NDArray[np.bool_]
    iterations: NDArray[np.int64]
    final_cost: NDArray[np.float64]
    grad_norm: NDArray[np.float64]


class _BatchFit:
    _fit_kind: int

    @classmethod
    def fit_lsq_batch(
        cls,
        poses: ArrayLike,
        params: ArrayLike,
        knots: ArrayLike,
        degree: int,
        init_ctrl: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        pin_start: int = 0,
        pin_end: int = 0,
        initial_damping: float = 1e-6,
        smoothness_weight: float = 0.0,
        max_iters: int = 50,
        grad_tol: float = 1e-10,
        step_tol: float = 1e-12,
        rel_cost_tol: float = 1e-12,
        *,
        initial_ctrl: ArrayLike | None = None,
        sample_weights: ArrayLike | None = None,
    ) -> BatchFitResult:
        if initial_ctrl is not None:
            if init_ctrl is not None:
                raise TypeError("Pass only one initial control array")
            init_ctrl = initial_ctrl
        if sample_weights is not None:
            if weights is not None:
                raise TypeError("Pass only one weight array")
            weights = sample_weights
        x = _as_f64_c_array(poses)
        u = _as_f64_c_array(params)
        k = _copy_readonly_f64(knots)
        if x.ndim != 3 or u.ndim != 1 or k.ndim != 1:
            raise DomainError("expected poses [B,M,D], params [M], knots [K]")
        w = None
        if weights is not None:
            w = _as_f64_c_array(weights)
            if w.shape not in ((u.size,), (len(x), u.size)):
                raise DomainError("weights must have shape [M] or [B,M]")
            w = w.reshape(-1)
        raw, flags, steps, costs, norms = _fit_batch(
            cls._fit_kind,
            degree,
            k,
            u,
            x,
            None if init_ctrl is None else _as_f64_c_array(init_ctrl),
            w,
            pin_start,
            pin_end,
            initial_damping,
            smoothness_weight,
            max_iters,
            grad_tol,
            step_tol,
            rel_cost_tol,
        )
        ctrl = np.asarray(raw, dtype=np.float64).reshape(
            len(x), len(k) - degree - 1, x.shape[2]
        )
        return BatchFitResult(
            ctrl,
            k,
            np.asarray(flags, dtype=np.bool_),
            np.asarray(steps, dtype=np.int64),
            np.asarray(costs, dtype=np.float64),
            np.asarray(norms, dtype=np.float64),
        )


class SO3Spline(_BatchFit):
    _fit_kind = 0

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
            raise DomainError(
                f"control_poses must be 2D (N, 4), got shape {ctrl.shape}"
            )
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
            raise DomainError(
                f"control_poses must be 2D (N, 4), got shape {ctrl.shape}"
            )
        knots = uniform_open_knots(
            int(degree), int(ctrl.shape[0]), float(dt), float(t0)
        )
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
        self, params: ArrayLike, max_order: int = 3, *, frame: jets.Frame = "body"
    ) -> SO3PoseJets:
        u = _as_f64_c_array(params)
        values = _core.eval_so3_jets(
            self._degree,
            self._knots,
            self._control_poses,
            u,
            int(max_order),
            frame=frame,
        )
        return SO3PoseJets(*values)

    def eval_jet(
        self, param: float, max_order: int = 3, *, frame: jets.Frame = "body"
    ) -> SO3PoseJets:
        return SO3PoseJets(
            *(x[0] for x in self.eval_jets([param], max_order, frame=frame))
        )

    def jet_jacobian_csr(
        self,
        params: ArrayLike,
        order: int = 0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        u = _as_f64_c_array(params)
        return so3_jet_jacobian_csr(
            self._degree, self._knots, self._control_poses, u, int(order)
        )

    def pose_jacobian_csr(
        self,
        params: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        return self.jet_jacobian_csr(params, order=0)

    @classmethod
    def fit_lsq(
        cls,
        degree: int,
        knots: ArrayLike,
        params: ArrayLike,
        target_poses: ArrayLike,
        initial_ctrl: ArrayLike | None = None,
        sample_weights: ArrayLike | None = None,
        pin_start: int = 0,
        pin_end: int = 0,
        initial_damping: float = 1e-6,
        smoothness_weight: float = 0.0,
        max_iters: int = 50,
        grad_tol: float = 1e-10,
        step_tol: float = 1e-12,
        rel_cost_tol: float = 1e-12,
    ) -> FitResult[SO3Spline]:
        return fit_so3_lsq(
            degree=degree,
            knots=knots,
            params=params,
            target_poses=target_poses,
            initial_ctrl=initial_ctrl,
            sample_weights=sample_weights,
            pin_start=pin_start,
            pin_end=pin_end,
            initial_damping=initial_damping,
            smoothness_weight=smoothness_weight,
            max_iters=max_iters,
            grad_tol=grad_tol,
            step_tol=step_tol,
            rel_cost_tol=rel_cost_tol,
        )


class SE3Spline(_BatchFit):
    _fit_kind = 1
    _split = False

    def __init__(self, degree: int, knots: ArrayLike, control_poses: ArrayLike) -> None:
        self._initialize(degree, _copy_readonly_f64(knots), control_poses)

    @classmethod
    def _from_fit(cls, degree, knots, controls):
        spline = cls.__new__(cls)
        spline._initialize(degree, knots, controls)
        return spline

    def _initialize(self, degree, knots, control_poses):
        self._degree = int(degree)
        self._knots = knots
        self._control_poses = _copy_readonly_f64(control_poses)
        if self._knots.ndim != 1 or self._control_poses.ndim != 2:
            raise DomainError("knots must be 1D and control_poses must be 2D (N, 7)")
        probe = np.empty(0, dtype=np.float64)
        eval_se3_jets(
            self._degree, self._knots, self._control_poses, probe, 0, split=self._split
        )
        self._domain = (
            float(self._knots[self._degree]),
            float(self._knots[self._control_poses.shape[0]]),
        )

    @classmethod
    def uniform_clamped(cls, degree: int, control_poses: ArrayLike) -> SE3Spline:
        ctrl = _as_f64_c_array(control_poses)
        if ctrl.ndim != 2:
            raise DomainError(
                f"control_poses must be 2D (N, 7), got shape {ctrl.shape}"
            )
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
            raise DomainError(
                f"control_poses must be 2D (N, 7), got shape {ctrl.shape}"
            )
        knots = uniform_open_knots(
            int(degree), int(ctrl.shape[0]), float(dt), float(t0)
        )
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
        self, params: ArrayLike, max_order: int = 3, *, frame: jets.Frame = "body"
    ) -> SE3PoseJets:
        u = _as_f64_c_array(params)
        values = _core.eval_se3_jets(
            self._degree,
            self._knots,
            self._control_poses,
            u,
            int(max_order),
            split=self._split,
            frame=frame,
        )
        return SE3PoseJets(*values)

    def eval_jet(
        self, param: float, max_order: int = 3, *, frame: jets.Frame = "body"
    ) -> SE3PoseJets:
        return SE3PoseJets(
            *(x[0] for x in self.eval_jets([param], max_order, frame=frame))
        )

    def jet_jacobian_csr(
        self,
        params: ArrayLike,
        order: int = 0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        u = _as_f64_c_array(params)
        return se3_jet_jacobian_csr(
            self._degree,
            self._knots,
            self._control_poses,
            u,
            int(order),
            split=self._split,
        )

    def pose_jacobian_csr(
        self,
        params: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]:
        return self.jet_jacobian_csr(params, order=0)

    @classmethod
    def fit_lsq(
        cls,
        degree: int,
        knots: ArrayLike,
        params: ArrayLike,
        target_poses: ArrayLike,
        initial_ctrl: ArrayLike | None = None,
        sample_weights: ArrayLike | None = None,
        pin_start: int = 0,
        pin_end: int = 0,
        initial_damping: float = 1e-6,
        smoothness_weight: float = 0.0,
        max_iters: int = 50,
        grad_tol: float = 1e-10,
        step_tol: float = 1e-12,
        rel_cost_tol: float = 1e-12,
    ) -> FitResult[SE3Spline]:
        return _fit_se3_lsq(
            cls,
            degree=degree,
            knots=knots,
            params=params,
            target_poses=target_poses,
            initial_ctrl=initial_ctrl,
            sample_weights=sample_weights,
            pin_start=pin_start,
            pin_end=pin_end,
            initial_damping=initial_damping,
            smoothness_weight=smoothness_weight,
            max_iters=max_iters,
            grad_tol=grad_tol,
            step_tol=step_tol,
            rel_cost_tol=rel_cost_tol,
        )


def fit_so3_lsq(
    degree: int,
    knots: ArrayLike,
    params: ArrayLike,
    target_poses: ArrayLike,
    initial_ctrl: ArrayLike | None = None,
    sample_weights: ArrayLike | None = None,
    pin_start: int = 0,
    pin_end: int = 0,
    initial_damping: float = 1e-6,
    smoothness_weight: float = 0.0,
    max_iters: int = 50,
    grad_tol: float = 1e-10,
    step_tol: float = 1e-12,
    rel_cost_tol: float = 1e-12,
) -> FitResult[SO3Spline]:
    knots_arr = _copy_readonly_f64(knots)
    params_arr = _as_f64_c_array(params)
    targets_arr = _as_f64_c_array(target_poses)
    if knots_arr.ndim != 1 or params_arr.ndim != 1 or targets_arr.ndim != 2:
        raise DomainError(
            "knots and params must be 1D and target_poses must be 2D (M, 4)"
        )
    init_arr: NDArray[np.float64] | None = None
    if initial_ctrl is not None:
        init_arr = _as_f64_c_array(initial_ctrl)
        if init_arr.ndim != 2:
            raise DomainError(
                f"initial_ctrl must be 2D (N, 4), got shape {init_arr.shape}"
            )
    weights_arr: NDArray[np.float64] | None = None
    if sample_weights is not None:
        weights_arr = _as_f64_c_array(sample_weights)
        if weights_arr.ndim != 1:
            raise DomainError(
                f"sample_weights must be 1D (M,), got shape {weights_arr.shape}"
            )
    if pin_start < 0 or pin_end < 0 or max_iters < 0 or degree < 0:
        raise DomainError(
            "degree, pin_start, pin_end, and max_iters must be non-negative"
        )
    ctrl, iterations, initial_cost, final_cost, max_res, grad_norm, converged = (
        _core_fit_so3_lsq(
            int(degree),
            knots_arr,
            params_arr,
            targets_arr,
            init_arr,
            weights_arr,
            int(pin_start),
            int(pin_end),
            float(initial_damping),
            float(smoothness_weight),
            int(max_iters),
            float(grad_tol),
            float(step_tol),
            float(rel_cost_tol),
        )
    )
    return FitResult(
        spline=SO3Spline(int(degree), knots_arr, ctrl),
        iterations=iterations,
        initial_cost=initial_cost,
        final_cost=final_cost,
        max_residual_norm=max_res,
        grad_norm=grad_norm,
        converged=converged,
    )


class SplitSE3Spline(SE3Spline):
    _fit_kind = 2
    _split = True

    def __init__(self, degree, knots, control_poses=None, *, ctrl_poses=None):
        if ctrl_poses is not None:
            if control_poses is not None:
                raise TypeError("Pass only one control array")
            control_poses = ctrl_poses
        if np.ndim(degree) == 2:
            degree, control_poses = control_poses, degree
        super().__init__(degree, knots, control_poses)


def fit_se3_lsq(
    degree: int,
    knots: ArrayLike,
    params: ArrayLike,
    target_poses: ArrayLike,
    initial_ctrl: ArrayLike | None = None,
    sample_weights: ArrayLike | None = None,
    pin_start: int = 0,
    pin_end: int = 0,
    initial_damping: float = 1e-6,
    smoothness_weight: float = 0.0,
    max_iters: int = 50,
    grad_tol: float = 1e-10,
    step_tol: float = 1e-12,
    rel_cost_tol: float = 1e-12,
) -> FitResult[SE3Spline]:
    return _fit_se3_lsq(
        SE3Spline,
        degree,
        knots,
        params,
        target_poses,
        initial_ctrl,
        sample_weights,
        pin_start,
        pin_end,
        initial_damping,
        smoothness_weight,
        max_iters,
        grad_tol,
        step_tol,
        rel_cost_tol,
    )


def _fit_se3_lsq(
    cls,
    degree: int,
    knots: ArrayLike,
    params: ArrayLike,
    target_poses: ArrayLike,
    initial_ctrl: ArrayLike | None = None,
    sample_weights: ArrayLike | None = None,
    pin_start: int = 0,
    pin_end: int = 0,
    initial_damping: float = 1e-6,
    smoothness_weight: float = 0.0,
    max_iters: int = 50,
    grad_tol: float = 1e-10,
    step_tol: float = 1e-12,
    rel_cost_tol: float = 1e-12,
) -> FitResult[SE3Spline]:
    knots_arr = _copy_readonly_f64(knots)
    params_arr = _as_f64_c_array(params)
    targets_arr = _as_f64_c_array(target_poses)
    if knots_arr.ndim != 1 or params_arr.ndim != 1 or targets_arr.ndim != 2:
        raise DomainError(
            "knots and params must be 1D and target_poses must be 2D (M, 7)"
        )
    init_arr: NDArray[np.float64] | None = None
    if initial_ctrl is not None:
        init_arr = _as_f64_c_array(initial_ctrl)
        if init_arr.ndim != 2:
            raise DomainError(
                f"initial_ctrl must be 2D (N, 7), got shape {init_arr.shape}"
            )
    weights_arr: NDArray[np.float64] | None = None
    if sample_weights is not None:
        weights_arr = _as_f64_c_array(sample_weights)
        if weights_arr.ndim != 1:
            raise DomainError(
                f"sample_weights must be 1D (M,), got shape {weights_arr.shape}"
            )
    if pin_start < 0 or pin_end < 0 or max_iters < 0 or degree < 0:
        raise DomainError(
            "degree, pin_start, pin_end, and max_iters must be non-negative"
        )
    ctrl, iterations, initial_cost, final_cost, max_res, grad_norm, converged = (
        _core_fit_se3_lsq(
            int(degree),
            knots_arr,
            params_arr,
            targets_arr,
            init_arr,
            weights_arr,
            int(pin_start),
            int(pin_end),
            float(initial_damping),
            float(smoothness_weight),
            int(max_iters),
            float(grad_tol),
            float(step_tol),
            float(rel_cost_tol),
            **({"split": True} if cls._split else {}),
        )
    )
    return FitResult(
        spline=cls._from_fit(int(degree), knots_arr, ctrl),
        iterations=iterations,
        initial_cost=initial_cost,
        final_cost=final_cost,
        max_residual_norm=max_res,
        grad_norm=grad_norm,
        converged=converged,
    )


__all__ = [
    "ChronoPathSE3Jets",
    "ChronoPathSE3JetsFull",
    "ChronoPathSE3JetsWithJerk",
    "ChronoPathSE3JetsWithQuat",
    "SO3Jets3",
    "SE3Jets3",
    "SO3PoseJets",
    "SE3PoseJets",
    "__version__",
    "SplitSE3Spline",
    "BasisError",
    "DomainError",
    "FitResult",
    "BatchFitResult",
    "LieError",
    "LieFlowError",
    "ConvergenceError",
    "NumericalOverflowError",
    "SE3Spline",
    "SO3Spline",
    "SingularityError",
    "eval_se3_jets",
    "eval_se3_jets_from_tangent",
    "eval_so3_jets",
    "eval_so3_jets_from_tangent",
    "fit_se3_lsq",
    "fit_so3_lsq",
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
    "so3_rminus",
    "se3_rminus",
    "split_se3_rminus",
    "so3_rplus",
    "so3_to_matrix",
    "so3_from_matrix",
    "split_se3_rplus",
    "uniform_clamped_knots",
    "uniform_open_knots",
    "vjp_se3_jets_from_tangent",
    "vjp_so3_jets_from_tangent",
]


def _rminus(target, base, width, split=False):
    from . import _groups

    target, base = _as_f64_c_array(target), _as_f64_c_array(base)
    if target.shape[-1:] != (width,) or base.shape[-1:] != (width,):
        raise ValueError("Invalid pose dimension")
    for pose in (target, base):
        if not np.isfinite(pose).all() or not pose[..., :4].any(axis=-1).all():
            raise LieError("Expected finite poses with nonzero quaternions")
    with np.errstate(over="ignore", invalid="ignore"):
        result = _groups.log(np, target, base, split)
    if not np.isfinite(result).all():
        raise NumericalOverflowError("Non-finite right difference")
    return result


def so3_rminus(target: ArrayLike, base: ArrayLike) -> NDArray[np.float64]:
    return _rminus(target, base, 4)


def se3_rminus(target: ArrayLike, base: ArrayLike) -> NDArray[np.float64]:
    return _rminus(target, base, 7)


def split_se3_rminus(target: ArrayLike, base: ArrayLike) -> NDArray[np.float64]:
    return _rminus(target, base, 7, True)


def split_se3_rplus(base: ArrayLike, delta: ArrayLike) -> NDArray[np.float64]:
    base, delta = _as_f64_c_array(base), _as_f64_c_array(delta)
    if base.shape[-1:] != (7,) or delta.shape != base.shape[:-1] + (6,):
        raise DomainError("expected matching poses (..., 7) and deltas (..., 6)")
    rotation = so3_rplus(base[..., :4], delta[..., 3:])
    with np.errstate(over="ignore", invalid="ignore"):
        translation = base[..., 4:] + delta[..., :3]
    if not np.isfinite(translation).all():
        raise NumericalOverflowError("Non-finite split translation")
    return np.concatenate((rotation, translation), axis=-1)
