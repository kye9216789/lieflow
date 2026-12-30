from __future__ import annotations

from typing import Any, Optional

from lieflow import _groups
from lieflow import _jets as jets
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
from numpy.typing import NDArray
import torch

from lieflow import _core


def _to_c_f64(tensor: torch.Tensor) -> NDArray[np.float64]:
    with torch._C._DisableFuncTorch():
        cur = tensor
        while torch._C._functorch.is_functorch_wrapped_tensor(cur):
            cur = torch._C._functorch.get_unwrapped(cur)
        primal, _ = torch.autograd.forward_ad.unpack_dual(cur)
        return np.ascontiguousarray(
            primal.detach().resolve_neg().cpu().numpy(), dtype=np.float64
        )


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
        raise TypeError(
            f"{name} must have dtype float32 or float64, got {tensor.dtype}"
        )


class _SO3JetsFromTangent(torch.autograd.Function):
    @staticmethod
    def forward(
        degree: int,
        knots: torch.Tensor,
        base_ctrl_q: torch.Tensor,
        delta_ctrl: torch.Tensor,
        params: torch.Tensor,
        max_order: int,
        left: bool,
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
            left=left,
        )
        return (
            _from_f64(rot, out_dtype, out_device),
            _from_f64(vel, out_dtype, out_device),
            _from_f64(acc, out_dtype, out_device),
            _from_f64(jerk, out_dtype, out_device),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        degree, knots, base_ctrl_q, delta_ctrl, params, max_order, ctx.left = inputs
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
        None,
    ]:
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Second-order differentiation (create_graph=True) is not supported"
            )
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
            left=ctx.left,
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
        return (None, None, None, grad_delta, grad_params, None, None)

    @staticmethod
    def jvp(
        ctx: Any,
        _d_degree: Any,
        _d_knots: Optional[torch.Tensor],
        _d_base_ctrl: Optional[torch.Tensor],
        d_delta_ctrl: Optional[torch.Tensor],
        d_params: Optional[torch.Tensor],
        _d_max_order: Any,
        _d_left: Any,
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
            left=ctx.left,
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
        left: bool,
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
            left=left,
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
        degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, ctx.left = inputs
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
        None,
    ]:
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Second-order differentiation (create_graph=True) is not supported"
            )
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
            left=ctx.left,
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
        return (None, None, None, grad_delta, grad_params, None, None)

    @staticmethod
    def jvp(
        ctx: Any,
        _d_degree: Any,
        _d_knots: Optional[torch.Tensor],
        _d_base_ctrl: Optional[torch.Tensor],
        d_delta_ctrl: Optional[torch.Tensor],
        d_params: Optional[torch.Tensor],
        _d_max_order: Any,
        _d_left: Any,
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
            left=ctx.left,
        )
        return (
            _from_f64(d_rot, ctx.out_dtype, ctx.out_device),
            _from_f64(d_trans, ctx.out_dtype, ctx.out_device),
            _from_f64(d_vel, ctx.out_dtype, ctx.out_device),
            _from_f64(d_acc, ctx.out_dtype, ctx.out_device),
            _from_f64(d_jerk, ctx.out_dtype, ctx.out_device),
        )


def _nvrtc_path() -> str:
    from pathlib import Path
    import os
    import sys

    if "LIEFLOW_NVRTC" in os.environ:
        return os.environ["LIEFLOW_NVRTC"]
    for root in sys.path:
        for path in Path(root).glob("nvidia/*/lib/libnvrtc.so*"):
            return str(path)
    return ""


_NVRTC = _nvrtc_path() if hasattr(_core, "_cuda_prewarm") else ""


def cuda_prewarm(device: int | str | torch.device = 0) -> None:
    if not hasattr(_core, "_cuda_prewarm"):
        raise RuntimeError("Rebuild lieflow-py with --features cuda")
    with torch.cuda.device(device):
        _core._cuda_prewarm(torch.cuda.current_stream().device.index, _NVRTC)


def _launch(k, b, d, u, p, order, bar=None, left=False):
    if not hasattr(_core, "_cuda_prewarm"):
        raise RuntimeError("Rebuild lieflow-py with --features cuda")
    batch, n, width = d.shape
    m = u.shape[1]
    if (
        d.dtype not in (torch.float32, torch.float64)
        or not d.is_cuda
        or any(
            t.dtype != d.dtype
            or t.device != d.device
            or not t.is_contiguous()
            or t.is_neg()
            for t in (k, b, d, u)
        )
        or width not in (3, 6)
        or not 1 <= p <= 8
        or n <= p
        or not 0 <= order <= 3
        or k.ndim != 2
        or k.shape[0] not in (1, batch)
        or k.shape[1] != n + p + 1
        or b.ndim != 3
        or b.shape[0] not in (1, batch)
        or b.shape[1:] != (n, width + 1)
        or u.shape != (batch, m)
    ):
        raise ValueError("Invalid CUDA jet buffers")
    if bar is not None and (
        bar.shape != (batch, m, 34) or bar.dtype != d.dtype or bar.device != d.device
    ):
        raise ValueError("Invalid CUDA cotangent")
    ctrl = d.new_empty((batch, n, 7))
    omega = d.new_empty((batch, n - 1, 6))
    status = torch.zeros(1, device=d.device, dtype=torch.uint32)
    out = d.new_empty((batch, m, 34)) if bar is None else bar.resolve_neg().contiguous()
    eta = gd = gu = None
    if bar is not None:
        eta = torch.zeros_like(d)
        gd = torch.empty_like(d)
        gu = torch.empty_like(u)
    if batch:
        config = [
            batch,
            n,
            m,
            p,
            order,
            width,
            int(k.size(0) > 1),
            int(b.size(0) > 1),
            int(d.dtype == torch.float64),
        ]
        tensors = (k, b, d, u, ctrl, omega, out)
        if bar is None:
            launch = _core._cuda_launch_forward_tensors
        else:
            launch = _core._cuda_launch_backward_tensors
            tensors += (eta, gd, gu)
        with torch.cuda.device(d.device):
            launch(
                d.device.index,
                config,
                (*tensors, status.view(torch.int32)),
                _NVRTC,
                left=left,
            )
    return (out, status) if bar is None else (gd, gu, status)


def _reject_forward_ad(*tensors):
    if any(
        torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in tensors
    ):
        raise NotImplementedError(
            "Forward-mode differentiation is not supported for LieFlow CUDA operators"
        )


if hasattr(torch.library, "custom_op") and hasattr(_core, "_cuda_prewarm"):

    @torch.library.custom_op("lieflow::jets", mutates_args=(), device_types="cuda")
    def _jets(
        k: torch.Tensor,
        b: torch.Tensor,
        d: torch.Tensor,
        u: torch.Tensor,
        p: int,
        order: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch(k, b, d, u, p, order)

    @_jets.register_fake
    def _fake(k, b, d, u, p, order):
        return d.new_empty((*u.shape, 34)), d.new_empty((1,), dtype=torch.uint32)

    @torch.library.custom_op("lieflow::vjp", mutates_args=(), device_types="cuda")
    def _vjp(
        k: torch.Tensor,
        b: torch.Tensor,
        d: torch.Tensor,
        u: torch.Tensor,
        p: int,
        order: int,
        bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(k, b, d, u, p, order, bar)

    @_vjp.register_fake
    def _fake_vjp(k, b, d, u, p, order, bar):
        return (
            torch.empty_like(d),
            torch.empty_like(u),
            d.new_empty((1,), dtype=torch.uint32),
        )

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:4])
        ctx.p, ctx.order = inputs[4:]
        ctx.mark_non_differentiable(output[1])

    def _backward(ctx, bar, _status):
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Second-order differentiation (create_graph=True) is not supported"
            )
        gd, gu, _ = _vjp(*ctx.saved_tensors, ctx.p, ctx.order, bar)
        return None, None, gd, gu, None, None

    _jets.register_autograd(_backward, setup_context=_setup)
    _jets_autograd = torch._library.autograd.make_autograd_impl(
        torch.ops.lieflow.jets.default, _jets
    )

    def _guarded_jets_autograd(keyset, k, b, d, u, p, order):
        _reject_forward_ad(k, b, d, u)
        return _jets_autograd(keyset, k, b, d, u, p, order)

    _cuda_dispatch = torch.library.Library("lieflow", "FRAGMENT")
    _cuda_dispatch.impl(
        "jets", _guarded_jets_autograd, "AutogradCUDA", with_keyset=True
    )

    @torch.library.custom_op("lieflow::left_jets", mutates_args=(), device_types="cuda")
    def _left_jets(
        k: torch.Tensor,
        b: torch.Tensor,
        d: torch.Tensor,
        u: torch.Tensor,
        p: int,
        order: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch(k, b, d, u, p, order, left=True)

    _left_jets.register_fake(_fake)

    @torch.library.custom_op("lieflow::left_vjp", mutates_args=(), device_types="cuda")
    def _left_vjp(
        k: torch.Tensor,
        b: torch.Tensor,
        d: torch.Tensor,
        u: torch.Tensor,
        p: int,
        order: int,
        bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(k, b, d, u, p, order, bar, left=True)

    _left_vjp.register_fake(_fake_vjp)

    def _left_backward(ctx, bar, status):
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Second-order differentiation (create_graph=True) is not supported"
            )
        gd, gu, _ = _left_vjp(*ctx.saved_tensors, ctx.p, ctx.order, bar)
        return None, None, gd, gu, None, None

    _left_jets.register_autograd(_left_backward, setup_context=_setup)

    _left_autograd = torch._library.autograd.make_autograd_impl(
        torch.ops.lieflow.left_jets.default, _left_jets
    )

    def _guard_left(keyset, k, b, d, u, p, order):
        _reject_forward_ad(k, b, d, u)
        return _left_autograd(keyset, k, b, d, u, p, order)

    _cuda_dispatch.impl("left_jets", _guard_left, "AutogradCUDA", with_keyset=True)

    def _launch_r3(k, x, u, p, order, bar=None):
        batch, n, width = x.shape
        if (
            width != 3
            or not x.is_cuda
            or any(
                t.device != x.device
                or t.dtype != x.dtype
                or not t.is_contiguous()
                or t.is_neg()
                for t in (k, x, u)
            )
            or (
                bar is not None
                and (
                    bar.device != x.device
                    or bar.dtype != x.dtype
                    or bar.shape != (*u.shape, 4, 3)
                )
            )
            or x.dtype not in (torch.float32, torch.float64)
            or k.ndim != 2
            or k.size(0) not in (1, batch)
            or k.size(1) != n + p + 1
            or u.ndim != 2
            or u.size(0) != batch
            or not 1 <= p <= 8
            or n <= p
            or not 0 <= order <= 3
        ):
            raise ValueError("Invalid CUDA translation buffers")
        status = torch.zeros(1, dtype=torch.uint32, device=x.device)
        config = [
            batch,
            n,
            u.size(1),
            p,
            order,
            0,
            int(k.size(0) > 1),
            0,
            int(x.dtype == torch.float64),
        ]
        if bar is None:
            out = x.new_empty((*u.shape, 4, 3))
            buffers = (k, x, u, out)
        else:
            gx, gu = torch.zeros_like(x), torch.empty_like(u)
            buffers = (k, x, u, bar.resolve_neg().contiguous(), gx, gu)
        if batch:
            with torch.cuda.device(x.device):
                _core._cuda_r3_tensors(
                    x.device.index,
                    config,
                    (*buffers, status.view(torch.int32)),
                    bar is not None,
                    _NVRTC,
                )
        return (out, status) if bar is None else (gx, gu)

    @torch.library.custom_op("lieflow::r3_jets", mutates_args=(), device_types="cuda")
    def _r3(
        k: torch.Tensor, x: torch.Tensor, u: torch.Tensor, p: int, order: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_r3(k, x, u, p, order)

    @_r3.register_fake
    def _r3_fake(k, x, u, p, order):
        return x.new_empty((*u.shape, 4, 3)), x.new_empty((1,), dtype=torch.uint32)

    @torch.library.custom_op("lieflow::r3_vjp", mutates_args=(), device_types="cuda")
    def _r3_vjp(
        k: torch.Tensor,
        x: torch.Tensor,
        u: torch.Tensor,
        p: int,
        order: int,
        bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_r3(k, x, u, p, order, bar)

    @_r3_vjp.register_fake
    def _r3_fake_vjp(k, x, u, p, order, bar):
        return torch.empty_like(x), torch.empty_like(u)

    def _r3_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:3])
        ctx.p, ctx.order = inputs[3:]
        ctx.mark_non_differentiable(output[1])

    def _r3_backward(ctx, bar, status):
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Second-order differentiation (create_graph=True) is not supported"
            )
        gx, gu = _r3_vjp(*ctx.saved_tensors, ctx.p, ctx.order, bar)
        return None, gx, gu, None, None

    _r3.register_autograd(_r3_backward, setup_context=_r3_setup)
    _r3_autograd = torch._library.autograd.make_autograd_impl(
        torch.ops.lieflow.r3_jets.default, _r3
    )

    def _guard_r3(keyset, k, x, u, p, order):
        _reject_forward_ad(k, x, u)
        return _r3_autograd(keyset, k, x, u, p, order)

    _cuda_dispatch.impl("r3_jets", _guard_r3, "AutogradCUDA", with_keyset=True)

    def _guard_cuda_vjp(name, op):
        impl = torch._library.autograd.make_autograd_impl(
            getattr(torch.ops.lieflow, name).default, op
        )

        def guarded(keyset, *args):
            _reject_forward_ad(*(arg for arg in args if isinstance(arg, torch.Tensor)))
            return impl(keyset, *args)

        _cuda_dispatch.impl(name, guarded, "AutogradCUDA", with_keyset=True)

    _guard_cuda_vjp("vjp", _vjp)
    _guard_cuda_vjp("left_vjp", _left_vjp)
    _guard_cuda_vjp("r3_vjp", _r3_vjp)


def _launch_group(base, x, bar=None, log=False):
    width = x.shape[-1] - int(log)
    if width not in (3, 6) or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("Invalid group tangent")
    shape = (*x.shape[:-1], width if log else width + 1)
    has_base = base.ndim != 1 or base.shape[0] != 0
    if has_base and base.shape != (*x.shape[:-1], width + 1):
        raise ValueError("Invalid group base")
    if bar is not None and bar.shape != shape:
        raise ValueError("Invalid group cotangent")
    status = x.new_zeros((1,), dtype=torch.uint32)
    args = (base, x) if has_base else (x,)
    if bar is None:
        y = x.new_empty(shape)
        args += (y,)
        result = (y, status)
    else:
        db, dx = torch.empty_like(base), torch.empty_like(x)
        args += (bar.resolve_neg().contiguous(),)
        args += (db, dx) if has_base else (dx,)
        result = (db, dx, status)
    if x.numel():
        with torch.cuda.device(x.device):
            launch = _core._cuda_group_log_tensors if log else _core._cuda_group_tensors
            launch(
                x.device.index,
                [
                    x.numel() // x.shape[-1],
                    width,
                    int(has_base),
                    int(x.dtype == torch.float64),
                ],
                (*args, status.view(torch.int32)),
                bar is not None,
                _NVRTC,
            )
    return result


if hasattr(torch.library, "custom_op") and hasattr(_core, "_cuda_group_tensors"):

    @torch.library.custom_op("lieflow::group", mutates_args=(), device_types="cuda")
    def _group(
        base: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_group(base, x)

    @_group.register_fake
    def _fake_group(base, x):
        return x.new_empty((*x.shape[:-1], x.shape[-1] + 1)), x.new_empty(
            (1,), dtype=torch.uint32
        )

    @torch.library.custom_op("lieflow::group_vjp", mutates_args=(), device_types="cuda")
    def _group_vjp(
        base: torch.Tensor, x: torch.Tensor, bar: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_group(base, x, bar)

    @_group_vjp.register_fake
    def _fake_group_vjp(base, x, bar):
        return (
            torch.empty_like(base),
            torch.empty_like(x),
            x.new_empty((1,), dtype=torch.uint32),
        )

    @torch.library.custom_op("lieflow::group_log", mutates_args=(), device_types="cuda")
    def _group_log(
        base: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_group(base, x, log=True)

    @_group_log.register_fake
    def _fake_group_log(base, x):
        return x.new_empty((*x.shape[:-1], x.shape[-1] - 1)), x.new_empty(
            (1,), dtype=torch.uint32
        )

    @torch.library.custom_op(
        "lieflow::group_log_vjp", mutates_args=(), device_types="cuda"
    )
    def _group_log_vjp(
        base: torch.Tensor, x: torch.Tensor, bar: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_group(base, x, bar, log=True)

    @_group_log_vjp.register_fake
    def _fake_group_log_vjp(base, x, bar):
        return (
            torch.empty_like(base),
            torch.empty_like(x),
            x.new_empty((1,), dtype=torch.uint32),
        )

    def _setup_group(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.mark_non_differentiable(output[1])

    def _back_group(ctx, bar, status):
        if torch.is_grad_enabled():
            raise NotImplementedError("CUDA group create_graph=True is unsupported")
        db, dx, _ = _group_vjp(*ctx.saved_tensors, bar)
        return db, dx

    _group.register_autograd(_back_group, setup_context=_setup_group)
    _guard_cuda_vjp("group", _group)

    def _back_log(ctx, bar, status):
        if torch.is_grad_enabled():
            raise NotImplementedError("CUDA group_log create_graph=True is unsupported")
        db, dx, _ = _group_log_vjp(*ctx.saved_tensors, bar)
        return db, dx

    def _back_log_vjp(ctx, *bars):
        raise NotImplementedError(
            "CUDA group_log_vjp higher derivatives are unsupported"
        )

    _group_log.register_autograd(_back_log, setup_context=_setup_group)
    _group_log_vjp.register_autograd(_back_log_vjp)
    _guard_cuda_vjp("group_log", _group_log)
    _guard_cuda_vjp("group_log_vjp", _group_log_vjp)
    _guard_cuda_vjp("group_vjp", _group_vjp)


def _pose_op(x, width, base=None):
    x = _real(x)
    if x.shape[-1] != width:
        raise ValueError("Invalid tangent width")
    if base is not None:
        base = _real(base)
        if base.shape[-1] != width + 1 or base.device != x.device:
            raise ValueError("Invalid base pose")
        dtype = torch.promote_types(base.dtype, x.dtype)
        base, x = base.to(dtype), x.to(dtype)
    if not x.is_cuda:
        return (
            _groups.exp(torch, x, width)
            if base is None
            else _groups.plus(torch, base, x, width)
        )
    if not hasattr(_core, "_cuda_group_tensors") or not hasattr(
        torch.library, "custom_op"
    ):
        raise RuntimeError(
            "CUDA group operations require lieflow-py/cuda and torch.library.custom_op"
        )
    if base is None:
        base = x.new_empty((0,))
    else:
        shape = torch.broadcast_shapes(base.shape[:-1], x.shape[:-1])
        base = base.expand(*shape, width + 1)
        x = x.expand(*shape, width)
    _reject_forward_ad(base, x)
    return _group(base.resolve_neg().contiguous(), x.resolve_neg().contiguous())[0]


def _real(x):
    if x.dtype not in (torch.float64, torch.float32, torch.bfloat16):
        raise TypeError("Expected FP64, FP32 or BF16")
    return x.float() if x.dtype == torch.bfloat16 else x


def so3_exp(omega):
    return _pose_op(omega, 3)


def so3_rplus(base_quat, omega):
    return _pose_op(omega, 3, base_quat)


def se3_exp(xi):
    return _pose_op(xi, 6)


def se3_rplus(base_pose, xi):
    return _pose_op(xi, 6, base_pose)


def split_se3_rplus(base_pose, xi):
    if base_pose.shape[-1] != 7 or xi.shape[-1] != 6:
        raise ValueError("Invalid split pose or tangent")
    q = so3_rplus(base_pose[..., :4], xi[..., 3:])
    return torch.cat((q, _real(base_pose[..., 4:]) + _real(xi[..., :3])), -1)


def rot6d_to_quat(rot6d):
    return _groups.rot6d(torch, _real(rot6d), _quat)


def _quat(r):
    a, b, c, d, e, f, g, h, i = r.flatten(-2).unbind(-1)
    rows = torch.stack(
        [
            torch.stack(row, -1)
            for row in (
                (1 + a + e + i, h - f, c - g, d - b),
                (h - f, 1 + a - e - i, b + d, c + g),
                (c - g, b + d, 1 - a + e - i, f + h),
                (d - b, c + g, f + h, 1 - a - e + i),
            )
        ],
        -2,
    )
    idx = torch.stack(
        (1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i), -1
    ).argmax(-1, keepdim=True)
    q = rows.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, 4)).squeeze(-2)
    return torch.nn.functional.normalize(q, dim=-1)


def _evaluate(p, k, b, d, u, order, width, return_status=False, left=False):
    implicit = d is None
    if implicit:
        d = b.new_zeros((*b.shape[:-1], width))
    single = d.ndim == 2
    if d.ndim not in (2, 3) or d.shape[-1] != width:
        raise ValueError("Invalid control shape")
    if d.is_cuda and any(
        not isinstance(t, torch.Tensor) or t.device != d.device for t in (b, k, u)
    ):
        raise ValueError("All CUDA inputs must reside on the same device")
    if d.is_cuda:
        _reject_forward_ad(d, u, k, b)
    k, b, u = torch.as_tensor(k), torch.as_tensor(b), torch.as_tensor(u)
    if not single and not d.size(0) and not d.is_cuda:
        if not 0 <= order <= 3 or not 1 <= p < d.size(1):
            raise ValueError("Invalid spline degree or derivative order")
        for t in (k, b, d, u):
            if t.device != d.device or not t.is_contiguous():
                raise ValueError("Invalid empty batch buffers")
            _validate_torch_dtype(t, "empty batch")
    if not single and u.ndim not in (1, 2):
        raise ValueError("Expected shared [M] or independent [B,M] queries")
    lead = tuple(u.shape) if single else (d.size(0), u.size(-1))
    if single:
        d = d.unsqueeze(0)
        u = u.resolve_neg().reshape(1, -1)
    elif u.ndim == 1:
        u = u.expand(d.size(0), -1)
    elif u.ndim != 2 or u.size(0) != d.size(0):
        raise ValueError("Expected shared [M] or independent [B,M] queries")
    batch, n, _ = d.shape
    if b.ndim == 2:
        b = b.unsqueeze(0)
    if k.ndim == 1:
        k = k.unsqueeze(0)
    if (
        b.ndim != 3
        or b.shape[0] not in (1, batch)
        or b.shape[1:] != (n, width + 1)
        or k.ndim != 2
        or k.shape[0] not in (1, batch)
        or k.size(1) != n + p + 1
    ):
        raise ValueError("Invalid base or knot shape")
    if b.requires_grad or (
        not d.is_cuda
        and not torch.compiler.is_compiling()
        and torch.autograd.forward_ad.unpack_dual(b).tangent is not None
    ):
        effective = b if implicit else (so3_rplus if width == 3 else se3_rplus)(b, d)
        b, local = _groups.local_coordinates(torch, effective, torch.detach)
        d = local.to(d.dtype)
    if d.is_cuda:
        if not hasattr(_core, "_cuda_prewarm") or not hasattr(
            torch.library, "custom_op"
        ):
            raise RuntimeError(
                "CUDA jets require lieflow-py/cuda and torch.library.custom_op"
            )
        if any(
            t.dtype not in (torch.float32, torch.float64, torch.bfloat16)
            for t in (k, b, d, u)
        ):
            raise TypeError("CUDA jets require floating-point inputs")
        dtype = torch.promote_types(d.dtype, u.dtype)
        work = torch.float32 if dtype == torch.bfloat16 else dtype
        op = _left_jets if left else _jets
        out, status = op(
            *(t.resolve_neg().to(work).contiguous() for t in (k, b, d, u)), p, order
        )
        out = out.to(dtype)
        values = (out[..., :9].reshape(*lead, 3, 3).contiguous(),)
        if width == 6:
            values += (out[..., 9:12].reshape(*lead, 3).contiguous(),)
        values += tuple(
            out[..., j + 6 - width : j + 6].reshape(*lead, width).contiguous()
            for j in (12, 18, 24)
        )
        return values + (status,) if return_status else values
    if return_status:
        raise ValueError("Device status is only available for CUDA")
    if not batch:
        zero = d.sum() + u.sum() * 0
        values = (zero.expand(*lead, 3, 3),)
        if width == 6:
            values += (zero.expand(*lead, 3),)
        return values + tuple(zero.expand(*lead, width) for _ in range(3))
    op = _SO3JetsFromTangent if width == 3 else _SE3JetsFromTangent
    rows = [
        op.apply(
            p,
            k[i % len(k)],
            b[i % len(b)],
            d[i],
            u[i],
            order,
            left,
        )
        for i in range(batch)
    ]
    values = tuple(
        (group[0] if single else torch.stack(group)).reshape(*lead, *group[0].shape[1:])
        for group in zip(*rows)
    )
    return values


def _check_outputs(outputs, status):
    if status is None and outputs[0].is_cuda:
        return None
    finite = torch.isfinite(outputs[0]).all()
    for i in range(1, len(outputs)):
        finite = finite & torch.isfinite(outputs[i]).all()
    if status is not None:
        return (status.view(torch.int32) | ((~finite).to(torch.int32) * 4)).view(
            torch.uint32
        )
    if torch.compiler.is_compiling():
        torch._assert_async(finite, "Non-finite jet output")
    elif not finite:
        raise _core.NumericalOverflowError("Non-finite jet output")
    return None


def _jet_result(result, status):
    status = _check_outputs(result, status)
    return (*result, status) if status is not None else result


def eval_so3_jets(
    degree: int,
    knots: torch.Tensor,
    base_ctrl_q: torch.Tensor,
    delta_ctrl: torch.Tensor = None,
    params: torch.Tensor = None,
    max_order: int = 3,
    *,
    s_query=None,
    side: str = "right",
    frame: jets.Frame = "body",
    return_status: bool = False,
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    values = _evaluate(
        int(degree),
        knots,
        base_ctrl_q,
        delta_ctrl,
        params,
        int(max_order),
        3,
        return_status=return_status,
        left=side == "left",
    )

    result = jets.transform(
        values[:-1] if return_status else values,
        max_order,
        frame,
        torch.linalg.cross,
        torch.cat,
    )
    return _jet_result(result, values[-1] if return_status else None)


def eval_se3_jets(
    degree: int,
    knots: torch.Tensor,
    base_ctrl_qt: torch.Tensor,
    delta_ctrl: torch.Tensor = None,
    params: torch.Tensor = None,
    max_order: int = 3,
    *,
    s_query=None,
    side: str = "right",
    frame: jets.Frame = "body",
    return_status: bool = False,
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    values = _evaluate(
        int(degree),
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        int(max_order),
        6,
        left=side == "left",
        return_status=return_status,
    )

    result = jets.transform(
        values[:-1] if return_status else values,
        max_order,
        frame,
        torch.linalg.cross,
        torch.cat,
    )
    return _jet_result(result, values[-1] if return_status else None)


so3_eval_jets = eval_so3_jets
se3_eval_jets = eval_se3_jets


def split_se3_eval_jets(
    degree,
    knots,
    base_ctrl_qt,
    delta_ctrl=None,
    params=None,
    max_order=3,
    *,
    s_query=None,
    side: str = "right",
    frame: jets.Frame = "body",
    return_status=False,
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if delta_ctrl is None:
        delta_ctrl = torch.zeros_like(base_ctrl_qt[..., 1:]).contiguous()
    if base_ctrl_qt.shape[-1] != 7 or delta_ctrl.shape[-1] != 6:
        raise ValueError(
            "Expected poses with seven components and six-component tangents"
        )
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    base_rotation = base_ctrl_qt[..., :4]
    if not delta_ctrl.is_cuda and delta_ctrl.ndim == 3 and not delta_ctrl.shape[0]:
        if not base_ctrl_qt.is_contiguous():
            raise ValueError("Invalid empty batch buffers")
        base_rotation = base_rotation.contiguous()
    rotation = eval_so3_jets(
        degree,
        knots,
        base_rotation,
        delta_ctrl[..., 3:],
        params,
        max_order,
        return_status=return_status,
        side=side,
    )
    lead = rotation[0].shape[:-2]
    dtype = rotation[0].dtype
    work = (
        (torch.float32 if dtype == torch.bfloat16 else dtype)
        if delta_ctrl.is_cuda
        else torch.float64
    )
    ctrl = base_ctrl_qt[..., 4:].to(work) + delta_ctrl[..., :3].to(work)
    k = knots.to(work)
    u = params.to(work)
    if delta_ctrl.ndim == 2:
        u = u.reshape(-1)
    elif u.ndim == 1:
        u = u.expand(delta_ctrl.shape[0], -1)
    if side == "left":
        k, ctrl, u = -torch.flip(k, (-1,)), torch.flip(ctrl, (-2,)), -u
    if delta_ctrl.is_cuda:
        if k.ndim == 1:
            k = k.unsqueeze(0)
        if ctrl.ndim == 2:
            ctrl = ctrl.unsqueeze(0)
        if u.ndim == 1:
            u = u.unsqueeze(0)
        rows, status = _r3(
            *(t.resolve_neg().to(work).contiguous() for t in (k, ctrl, u)),
            degree,
            max_order,
        )
        translation = rows.unbind(-2)
    else:
        translation = jets.translation_jets(torch, degree, k, ctrl, u, max_order)
    translation = tuple(x.to(dtype).reshape(lead + (3,)) for x in translation)
    if side == "left":
        t, v, a, j = translation
        translation = (t, -v, a, -j)
    result = jets.combine(
        (rotation[0], rotation[1], rotation[2], rotation[3]),
        translation,
        max_order,
        frame,
        torch.linalg.cross,
        torch.cat,
        torch.swapaxes,
    )
    if return_status:
        status = (rotation[-1].view(torch.int32) | status.view(torch.int32)).view(
            torch.uint32
        )
    return _jet_result(result, status if return_status else None)


def _chronopath(
    fn,
    side,
    degree,
    knots,
    base_ctrl_qt,
    delta_ctrl,
    params,
    return_jerk,
    return_quat,
    frame,
    return_status=False,
):
    extra = {} if side is None else {"side": side}
    values = fn(
        degree,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        3 if return_jerk else 2,
        frame=frame,
        return_status=return_status,
        **extra,
    )
    out = (values[0], values[1], values[2], values[3], values[4])
    status = values[-1] if return_status else None
    if return_quat:
        q = _quat(values[0])
        pose_quat = torch.cat((torch.where(q[..., :1] < 0, -q, q), values[1]), -1)
        status = _check_outputs((pose_quat,), status)
        out += (pose_quat,)
    result = jets.chrono(out, return_jerk, return_quat)
    return (*result, status) if return_status else result


def chronopath_se3_jets(
    degree,
    knots,
    base_ctrl_qt,
    delta_ctrl=None,
    params=None,
    *,
    s_query=None,
    side: str = "right",
    return_jerk=False,
    return_quat=False,
    frame: jets.Frame = "body",
    return_status=False,
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    return _chronopath(
        eval_se3_jets,
        side,
        degree,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        return_jerk,
        return_quat,
        frame,
        return_status=return_status,
    )


def chronopath_split_se3_jets(
    degree,
    knots,
    base_ctrl_qt,
    delta_ctrl=None,
    params=None,
    *,
    s_query=None,
    side: str = "right",
    return_jerk=False,
    return_quat=False,
    frame: jets.Frame = "body",
    return_status=False,
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    return _chronopath(
        split_se3_eval_jets,
        side,
        degree,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        return_jerk,
        return_quat,
        frame,
        return_status=return_status,
    )


__all__ = [
    "so3_exp",
    "so3_log",
    "so3_rminus",
    "se3_log",
    "se3_rminus",
    "split_se3_rminus",
    "se3_exp",
    "so3_rplus",
    "se3_rplus",
    "split_se3_rplus",
    "rot6d_to_quat",
    "ChronoPathSE3Jets",
    "ChronoPathSE3JetsFull",
    "ChronoPathSE3JetsWithJerk",
    "ChronoPathSE3JetsWithQuat",
    "SO3Jets3",
    "SE3Jets3",
    "SO3PoseJets",
    "SE3PoseJets",
    "so3_eval_jets",
    "se3_eval_jets",
    "split_se3_eval_jets",
    "chronopath_split_se3_jets",
    "chronopath_se3_jets",
    "eval_se3_jets",
    "eval_so3_jets",
    "mask_where",
    "cuda_prewarm",
]


def _log_map(target, width, base=None):
    target = _real(target)
    if not target.ndim or target.shape[-1] != width + 1:
        raise ValueError("Invalid target pose")
    if base is not None:
        base = _real(base)
        if not base.ndim or base.shape[-1] != width + 1 or base.device != target.device:
            raise ValueError("Invalid base pose")
        dtype = torch.promote_types(target.dtype, base.dtype)
        target, base = torch.broadcast_tensors(target.to(dtype), base.to(dtype))
    if not target.is_cuda:
        return _groups.log(torch, target, base)
    if not hasattr(_core, "_cuda_group_log_tensors") or not hasattr(
        torch.library, "custom_op"
    ):
        raise RuntimeError(
            "CUDA logs require lieflow-py/cuda and torch.library.custom_op"
        )
    if base is None:
        base = target.new_empty((0,))
    _reject_forward_ad(base, target)
    return _group_log(
        base.resolve_neg().contiguous(), target.resolve_neg().contiguous()
    )[0]


def split_se3_rminus(target, base):
    if target.shape[-1:] != (7,) or base.shape[-1:] != (7,):
        raise ValueError("Expected seven pose coordinates")
    if target.device != base.device:
        raise ValueError("Invalid base pose")
    dp = _real(target)[..., 4:] - _real(base)[..., 4:]
    return torch.cat((dp, so3_rminus(target[..., :4], base[..., :4])), -1)


def so3_log(q):
    return _log_map(q, 3)


def so3_rminus(target, base):
    return _log_map(target, 3, base)


def se3_log(pose):
    return _log_map(pose, 6)


def se3_rminus(target, base):
    return _log_map(target, 6, base)
