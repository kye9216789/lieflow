from typing import Optional
import numpy as np
from numpy.typing import NDArray

class LieError(ValueError): ...
class DomainError(LieError): ...
class SingularityError(LieError): ...
class NumericalOverflowError(LieError): ...
class BasisError(LieError): ...

def so3_exp(omega: NDArray[np.float64]) -> NDArray[np.float64]: ...
def so3_log(q: NDArray[np.float64]) -> NDArray[np.float64]: ...
def so3_to_matrix(q: NDArray[np.float64]) -> NDArray[np.float64]: ...
def so3_rplus(q: NDArray[np.float64], delta: NDArray[np.float64]) -> NDArray[np.float64]: ...

def se3_exp(xi: NDArray[np.float64]) -> NDArray[np.float64]: ...
def se3_log(qt: NDArray[np.float64]) -> NDArray[np.float64]: ...
def se3_to_matrix(qt: NDArray[np.float64]) -> NDArray[np.float64]: ...
def se3_rplus(qt: NDArray[np.float64], delta: NDArray[np.float64]) -> NDArray[np.float64]: ...

__version__: str
def uniform_clamped_knots(degree: int, num_ctrl: int, t0: float = 0.0, t1: float = 1.0) -> NDArray[np.float64]: ...
def uniform_open_knots(
    degree: int,
    num_ctrl: int,
    dt: float = 1.0,
    t0: float = 0.0,
) -> NDArray[np.float64]: ...

def eval_so3_jets(
    degree: int,
    knots: NDArray[np.float64],
    ctrl_q: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def eval_se3_jets(
    degree: int,
    knots: NDArray[np.float64],
    ctrl_qt: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    *, split: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def eval_so3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_q: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    *, left: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def eval_se3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_qt: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    *, left: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def vjp_so3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_q: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    bar_rot: Optional[NDArray[np.float64]] = None,
    bar_vel: Optional[NDArray[np.float64]] = None,
    bar_acc: Optional[NDArray[np.float64]] = None,
    bar_jerk: Optional[NDArray[np.float64]] = None,
    *, left: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def vjp_se3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_qt: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    bar_rot: Optional[NDArray[np.float64]] = None,
    bar_trans: Optional[NDArray[np.float64]] = None,
    bar_vel: Optional[NDArray[np.float64]] = None,
    bar_acc: Optional[NDArray[np.float64]] = None,
    bar_jerk: Optional[NDArray[np.float64]] = None,
    *, left: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def jvp_so3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_q: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    d_delta_ctrl: Optional[NDArray[np.float64]] = None,
    d_params: Optional[NDArray[np.float64]] = None,
    *, left: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def jvp_se3_jets_from_tangent(
    degree: int,
    knots: NDArray[np.float64],
    base_ctrl_qt: NDArray[np.float64],
    delta_ctrl: NDArray[np.float64],
    params: NDArray[np.float64],
    max_order: int,
    d_delta_ctrl: Optional[NDArray[np.float64]] = None,
    d_params: Optional[NDArray[np.float64]] = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def so3_jet_jacobian_csr(
    degree: int,
    knots: NDArray[np.float64],
    ctrl_q: NDArray[np.float64],
    params: NDArray[np.float64],
    order: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]: ...

def se3_jet_jacobian_csr(
    degree: int,
    knots: NDArray[np.float64],
    ctrl_qt: NDArray[np.float64],
    params: NDArray[np.float64],
    order: int,
    *, split: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], int, int]: ...

def fit_so3_lsq(
    degree: int,
    knots: NDArray[np.float64],
    params: NDArray[np.float64],
    target_poses: NDArray[np.float64],
    initial_ctrl: Optional[NDArray[np.float64]] = None,
    sample_weights: Optional[NDArray[np.float64]] = None,
    pin_start: int = 0,
    pin_end: int = 0,
    initial_damping: float = 1e-6,
    smoothness_weight: float = 0.0,
    max_iters: int = 50,
    grad_tol: float = 1e-10,
    step_tol: float = 1e-12,
    rel_cost_tol: float = 1e-12,
) -> tuple[NDArray[np.float64], int, float, float, float, float, bool]: ...

def fit_se3_lsq(
    degree: int,
    knots: NDArray[np.float64],
    params: NDArray[np.float64],
    target_poses: NDArray[np.float64],
    initial_ctrl: Optional[NDArray[np.float64]] = None,
    sample_weights: Optional[NDArray[np.float64]] = None,
    pin_start: int = 0,
    pin_end: int = 0,
    initial_damping: float = 1e-6,
    smoothness_weight: float = 0.0,
    max_iters: int = 50,
    grad_tol: float = 1e-10,
    step_tol: float = 1e-12,
    rel_cost_tol: float = 1e-12,
    *, split: bool = False,
) -> tuple[NDArray[np.float64], int, float, float, float, float, bool]: ...

def _cuda_xla_ffi_targets() -> dict[str, object]: ...
def _cuda_prewarm(device: int, nvrtc: str) -> None: ...
def _cuda_launch_forward_tensors(device: int, config: list[int], buffers: tuple[object, ...], nvrtc: str, *, left: bool = False) -> None: ...
def _cuda_launch_backward_tensors(device: int, config: list[int], buffers: tuple[object, ...], nvrtc: str, *, left: bool = False) -> None: ...

def _cuda_r3_tensors(device: int, config: list[int], buffers: tuple[object, ...], back: bool, nvrtc: str) -> None: ...
def _cuda_group_log_tensors(device: int, config: list[int], buffers: tuple[object, ...], back: bool, nvrtc: str) -> None: ...
def _cuda_group_tensors(device: int, config: list[int], buffers: tuple[object, ...], back: bool, nvrtc: str) -> None: ...

def fit_batch(
    kind: int,
    degree: int,
    knots: NDArray[np.float64],
    params: NDArray[np.float64],
    poses: NDArray[np.float64],
    initial: Optional[NDArray[np.float64]],
    weights: Optional[NDArray[np.float64]],
    pin_start: int,
    pin_end: int,
    initial_damping: float,
    smoothness_weight: float,
    max_iters: int,
    grad_tol: float,
    step_tol: float,
    rel_cost_tol: float,
) -> tuple[list[float], list[bool], list[int], list[float], list[float]]: ...
