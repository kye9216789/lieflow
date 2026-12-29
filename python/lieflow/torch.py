from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
import torch

from lieflow import _core


def _to_c_f64(tensor: torch.Tensor) -> NDArray[np.float64]:
    with torch._C._DisableFuncTorch():
        cur = tensor
        while torch._C._functorch.is_functorch_wrapped_tensor(cur):
            cur = torch._C._functorch.get_unwrapped(cur)
        primal, _ = torch.autograd.forward_ad.unpack_dual(cur)
        return np.ascontiguousarray(primal.detach().resolve_neg().cpu().numpy(), dtype=np.float64)


def _opt_to_c_f64(tensor: Optional[torch.Tensor]) -> Optional[NDArray[np.float64]]:
    if tensor is None:
        return None
    return _to_c_f64(tensor)


def _from_f64(
    arr: NDArray[np.float64],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(arr))
        .to(dtype=dtype)
        .to(device=device)
        .contiguous()
    )


def mask_where(mask: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, values, torch.zeros_like(values))


def _validate_torch_dtype(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have dtype float32 or float64, got {tensor.dtype}")


class _SO3JetsFromTangent(torch.autograd.Function):
    @staticmethod
    def forward(
        degree: int,
        knots: torch.Tensor,
        base_ctrl_q: torch.Tensor,
        delta_ctrl: torch.Tensor,
        params: torch.Tensor,
        max_order: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_torch_dtype(delta_ctrl, "delta_ctrl")
        _validate_torch_dtype(params, "params")
        out_dtype = torch.promote_types(delta_ctrl.dtype, params.dtype)
        out_device = delta_ctrl.device
        rot, vel, acc, jerk = _core.eval_so3_jets_from_tangent(
            int(degree),
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_q),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            int(max_order),
        )
        return (
            _from_f64(rot, out_dtype, out_device),
            _from_f64(vel, out_dtype, out_device),
            _from_f64(acc, out_dtype, out_device),
            _from_f64(jerk, out_dtype, out_device),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        degree, knots, base_ctrl_q, delta_ctrl, params, max_order = inputs
        ctx.degree = int(degree)
        ctx.max_order = int(max_order)
        ctx.out_dtype = torch.promote_types(delta_ctrl.dtype, params.dtype)
        ctx.out_device = delta_ctrl.device
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(knots, base_ctrl_q, delta_ctrl, params)
        ctx.save_for_forward(knots, base_ctrl_q, delta_ctrl, params)

    @staticmethod
    def backward(
        ctx: Any,
        bar_rot: Optional[torch.Tensor],
        bar_vel: Optional[torch.Tensor],
        bar_acc: Optional[torch.Tensor],
        bar_jerk: Optional[torch.Tensor],
    ) -> tuple[
        None,
        None,
        None,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None,
    ]:
        if torch.is_grad_enabled():
            raise NotImplementedError("Second-order differentiation (create_graph=True) is not supported")
        knots, base_ctrl_q, delta_ctrl, params = ctx.saved_tensors
        bar_delta_np, bar_params_np = _core.vjp_so3_jets_from_tangent(
            ctx.degree,
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_q),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            ctx.max_order,
            _opt_to_c_f64(bar_rot),
            _opt_to_c_f64(bar_vel),
            _opt_to_c_f64(bar_acc),
            _opt_to_c_f64(bar_jerk),
        )
        grad_delta = (
            _from_f64(bar_delta_np, delta_ctrl.dtype, delta_ctrl.device)
            if ctx.needs_input_grad[3]
            else None
        )
        grad_params = (
            _from_f64(bar_params_np, params.dtype, params.device)
            if ctx.needs_input_grad[4]
            else None
        )
        return (None, None, None, grad_delta, grad_params, None)

    @staticmethod
    def jvp(
        ctx: Any,
        _d_degree: Any,
        _d_knots: Optional[torch.Tensor],
        _d_base_ctrl: Optional[torch.Tensor],
        d_delta_ctrl: Optional[torch.Tensor],
        d_params: Optional[torch.Tensor],
        _d_max_order: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        knots, base_ctrl_q, delta_ctrl, params = ctx.saved_tensors
        d_rot, d_vel, d_acc, d_jerk = _core.jvp_so3_jets_from_tangent(
            ctx.degree,
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_q),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            ctx.max_order,
            _opt_to_c_f64(d_delta_ctrl),
            _opt_to_c_f64(d_params),
        )
        return (
            _from_f64(d_rot, ctx.out_dtype, ctx.out_device),
            _from_f64(d_vel, ctx.out_dtype, ctx.out_device),
            _from_f64(d_acc, ctx.out_dtype, ctx.out_device),
            _from_f64(d_jerk, ctx.out_dtype, ctx.out_device),
        )


class _SE3JetsFromTangent(torch.autograd.Function):
    @staticmethod
    def forward(
        degree: int,
        knots: torch.Tensor,
        base_ctrl_qt: torch.Tensor,
        delta_ctrl: torch.Tensor,
        params: torch.Tensor,
        max_order: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_torch_dtype(delta_ctrl, "delta_ctrl")
        _validate_torch_dtype(params, "params")
        out_dtype = torch.promote_types(delta_ctrl.dtype, params.dtype)
        out_device = delta_ctrl.device
        rot, trans, vel, acc, jerk = _core.eval_se3_jets_from_tangent(
            int(degree),
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_qt),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            int(max_order),
        )
        return (
            _from_f64(rot, out_dtype, out_device),
            _from_f64(trans, out_dtype, out_device),
            _from_f64(vel, out_dtype, out_device),
            _from_f64(acc, out_dtype, out_device),
            _from_f64(jerk, out_dtype, out_device),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        degree, knots, base_ctrl_qt, delta_ctrl, params, max_order = inputs
        ctx.degree = int(degree)
        ctx.max_order = int(max_order)
        ctx.out_dtype = torch.promote_types(delta_ctrl.dtype, params.dtype)
        ctx.out_device = delta_ctrl.device
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(knots, base_ctrl_qt, delta_ctrl, params)
        ctx.save_for_forward(knots, base_ctrl_qt, delta_ctrl, params)

    @staticmethod
    def backward(
        ctx: Any,
        bar_rot: Optional[torch.Tensor],
        bar_trans: Optional[torch.Tensor],
        bar_vel: Optional[torch.Tensor],
        bar_acc: Optional[torch.Tensor],
        bar_jerk: Optional[torch.Tensor],
    ) -> tuple[
        None,
        None,
        None,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None,
    ]:
        if torch.is_grad_enabled():
            raise NotImplementedError("Second-order differentiation (create_graph=True) is not supported")
        knots, base_ctrl_qt, delta_ctrl, params = ctx.saved_tensors
        bar_delta_np, bar_params_np = _core.vjp_se3_jets_from_tangent(
            ctx.degree,
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_qt),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            ctx.max_order,
            _opt_to_c_f64(bar_rot),
            _opt_to_c_f64(bar_trans),
            _opt_to_c_f64(bar_vel),
            _opt_to_c_f64(bar_acc),
            _opt_to_c_f64(bar_jerk),
        )
        grad_delta = (
            _from_f64(bar_delta_np, delta_ctrl.dtype, delta_ctrl.device)
            if ctx.needs_input_grad[3]
            else None
        )
        grad_params = (
            _from_f64(bar_params_np, params.dtype, params.device)
            if ctx.needs_input_grad[4]
            else None
        )
        return (None, None, None, grad_delta, grad_params, None)

    @staticmethod
    def jvp(
        ctx: Any,
        _d_degree: Any,
        _d_knots: Optional[torch.Tensor],
        _d_base_ctrl: Optional[torch.Tensor],
        d_delta_ctrl: Optional[torch.Tensor],
        d_params: Optional[torch.Tensor],
        _d_max_order: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        knots, base_ctrl_qt, delta_ctrl, params = ctx.saved_tensors
        d_rot, d_trans, d_vel, d_acc, d_jerk = _core.jvp_se3_jets_from_tangent(
            ctx.degree,
            _to_c_f64(knots),
            _to_c_f64(base_ctrl_qt),
            _to_c_f64(delta_ctrl),
            _to_c_f64(params),
            ctx.max_order,
            _opt_to_c_f64(d_delta_ctrl),
            _opt_to_c_f64(d_params),
        )
        return (
            _from_f64(d_rot, ctx.out_dtype, ctx.out_device),
            _from_f64(d_trans, ctx.out_dtype, ctx.out_device),
            _from_f64(d_vel, ctx.out_dtype, ctx.out_device),
            _from_f64(d_acc, ctx.out_dtype, ctx.out_device),
            _from_f64(d_jerk, ctx.out_dtype, ctx.out_device),
        )


def eval_so3_jets(
    degree: int,
    knots: torch.Tensor,
    base_ctrl_q: torch.Tensor,
    delta_ctrl: torch.Tensor,
    params: torch.Tensor,
    max_order: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _SO3JetsFromTangent.apply(
        int(degree),
        torch.as_tensor(knots),
        torch.as_tensor(base_ctrl_q),
        delta_ctrl,
        params,
        int(max_order),
    )
    return out


def eval_se3_jets(
    degree: int,
    knots: torch.Tensor,
    base_ctrl_qt: torch.Tensor,
    delta_ctrl: torch.Tensor,
    params: torch.Tensor,
    max_order: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _SE3JetsFromTangent.apply(
        int(degree),
        torch.as_tensor(knots),
        torch.as_tensor(base_ctrl_qt),
        delta_ctrl,
        params,
        int(max_order),
    )
    return out


def chronopath_se3_jets(
    degree: int,
    knots: torch.Tensor,
    base_ctrl_qt: torch.Tensor,
    delta_ctrl: torch.Tensor,
    params: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    params_t = params if isinstance(params, torch.Tensor) else torch.as_tensor(params)
    lead_shape = tuple(params_t.shape)
    flat_params = params_t.resolve_neg().reshape(-1)
    rot, trans, xi_s, xi_ss, _ = eval_se3_jets(
        degree,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        flat_params,
        max_order=2,
    )
    return (
        rot.reshape((*lead_shape, 3, 3)).contiguous(),
        trans.reshape((*lead_shape, 3)).contiguous(),
        xi_s.reshape((*lead_shape, 6)).contiguous(),
        xi_ss.reshape((*lead_shape, 6)).contiguous(),
    )


__all__ = [
    "chronopath_se3_jets",
    "eval_se3_jets",
    "eval_so3_jets",
    "mask_where",
]
