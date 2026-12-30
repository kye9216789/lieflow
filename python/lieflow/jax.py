from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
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

from lieflow import _core, _jax_cuda


def _as_c_f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _default_real_float_dtype() -> jnp.dtype:
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def _as_real_float_array(values: Any) -> jax.Array:
    arr = jnp.asarray(values)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr
    return arr.astype(_default_real_float_dtype())


def _promote_real_float_dtype(*arrays: jax.Array) -> jnp.dtype:
    default_dtype = _default_real_float_dtype()
    real_dtypes = [
        arr.dtype if jnp.issubdtype(arr.dtype, jnp.floating) else default_dtype
        for arr in arrays
    ]
    return jnp.result_type(*real_dtypes)


@partial(jax.custom_vjp, nondiff_argnums=(0, 5, 6))
def _so3_jets_impl(
    degree: int,
    knots: jax.Array,
    base_ctrl_q: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
    left: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m = int(params.shape[0])
    out_dtype = _promote_real_float_dtype(delta_ctrl, params)
    np_out_dtype = np.dtype(out_dtype)

    def _cb(k_np: np.ndarray, b_np: np.ndarray, d_np: np.ndarray, p_np: np.ndarray):
        rot, vel, acc, jerk = _core.eval_so3_jets_from_tangent(
            degree,
            _as_c_f64(k_np),
            _as_c_f64(b_np),
            _as_c_f64(d_np),
            _as_c_f64(p_np),
            max_order,
            left=left,
        )
        return (
            np.ascontiguousarray(rot, dtype=np_out_dtype),
            np.ascontiguousarray(vel, dtype=np_out_dtype),
            np.ascontiguousarray(acc, dtype=np_out_dtype),
            np.ascontiguousarray(jerk, dtype=np_out_dtype),
        )

    result_shapes = (
        jax.ShapeDtypeStruct((m, 3, 3), out_dtype),
        jax.ShapeDtypeStruct((m, 3), out_dtype),
        jax.ShapeDtypeStruct((m, 3), out_dtype),
        jax.ShapeDtypeStruct((m, 3), out_dtype),
    )
    return jax.pure_callback(
        _cb,
        result_shapes,
        knots,
        base_ctrl_q,
        delta_ctrl,
        params,
        vmap_method="sequential",
    )


def _so3_jets_fwd(
    degree: int,
    knots: jax.Array,
    base_ctrl_q: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
    left: bool,
):
    out = _so3_jets_impl(
        degree, knots, base_ctrl_q, delta_ctrl, params, max_order, left
    )
    return out, (knots, base_ctrl_q, delta_ctrl, params)


def _so3_jets_bwd(
    degree: int,
    max_order: int,
    left: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    cotangents: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
):
    knots, base_ctrl_q, delta_ctrl, params = res
    bar_rot, bar_vel, bar_acc, bar_jerk = cotangents
    n = int(delta_ctrl.shape[0])
    m = int(params.shape[0])
    delta_dtype = _promote_real_float_dtype(delta_ctrl)
    params_dtype = _promote_real_float_dtype(params)
    np_delta_dtype = np.dtype(delta_dtype)
    np_params_dtype = np.dtype(params_dtype)

    def _cb(
        k_np: np.ndarray,
        b_np: np.ndarray,
        d_np: np.ndarray,
        p_np: np.ndarray,
        br_np: np.ndarray,
        bv_np: np.ndarray,
        ba_np: np.ndarray,
        bj_np: np.ndarray,
    ):
        bar_delta, bar_params = _core.vjp_so3_jets_from_tangent(
            degree,
            _as_c_f64(k_np),
            _as_c_f64(b_np),
            _as_c_f64(d_np),
            _as_c_f64(p_np),
            max_order,
            _as_c_f64(br_np),
            _as_c_f64(bv_np),
            _as_c_f64(ba_np),
            _as_c_f64(bj_np),
            left=left,
        )
        return (
            np.ascontiguousarray(bar_delta, dtype=np_delta_dtype),
            np.ascontiguousarray(bar_params, dtype=np_params_dtype),
        )

    result_shapes = (
        jax.ShapeDtypeStruct((n, 3), delta_dtype),
        jax.ShapeDtypeStruct((m,), params_dtype),
    )
    bar_delta, bar_params = jax.pure_callback(
        _cb,
        result_shapes,
        knots,
        base_ctrl_q,
        delta_ctrl,
        params,
        bar_rot,
        bar_vel,
        bar_acc,
        bar_jerk,
        vmap_method="sequential",
    )
    return (jnp.zeros_like(knots), jnp.zeros_like(base_ctrl_q), bar_delta, bar_params)


_so3_jets_impl.defvjp(_so3_jets_fwd, _so3_jets_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(0, 5, 6))
def _se3_jets_impl(
    degree: int,
    knots: jax.Array,
    base_ctrl_qt: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
    left: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    m = int(params.shape[0])
    out_dtype = _promote_real_float_dtype(delta_ctrl, params)
    np_out_dtype = np.dtype(out_dtype)

    def _cb(k_np: np.ndarray, b_np: np.ndarray, d_np: np.ndarray, p_np: np.ndarray):
        rot, trans, vel, acc, jerk = _core.eval_se3_jets_from_tangent(
            degree,
            _as_c_f64(k_np),
            _as_c_f64(b_np),
            _as_c_f64(d_np),
            _as_c_f64(p_np),
            max_order,
            left=left,
        )
        return (
            np.ascontiguousarray(rot, dtype=np_out_dtype),
            np.ascontiguousarray(trans, dtype=np_out_dtype),
            np.ascontiguousarray(vel, dtype=np_out_dtype),
            np.ascontiguousarray(acc, dtype=np_out_dtype),
            np.ascontiguousarray(jerk, dtype=np_out_dtype),
        )

    result_shapes = (
        jax.ShapeDtypeStruct((m, 3, 3), out_dtype),
        jax.ShapeDtypeStruct((m, 3), out_dtype),
        jax.ShapeDtypeStruct((m, 6), out_dtype),
        jax.ShapeDtypeStruct((m, 6), out_dtype),
        jax.ShapeDtypeStruct((m, 6), out_dtype),
    )
    return jax.pure_callback(
        _cb,
        result_shapes,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        vmap_method="sequential",
    )


def _se3_jets_fwd(
    degree: int,
    knots: jax.Array,
    base_ctrl_qt: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
    left: bool,
):
    out = _se3_jets_impl(
        degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, left
    )
    return out, (knots, base_ctrl_qt, delta_ctrl, params)


def _se3_jets_bwd(
    degree: int,
    max_order: int,
    left: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    cotangents: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
):
    knots, base_ctrl_qt, delta_ctrl, params = res
    bar_rot, bar_trans, bar_vel, bar_acc, bar_jerk = cotangents
    n = int(delta_ctrl.shape[0])
    m = int(params.shape[0])
    delta_dtype = _promote_real_float_dtype(delta_ctrl)
    params_dtype = _promote_real_float_dtype(params)
    np_delta_dtype = np.dtype(delta_dtype)
    np_params_dtype = np.dtype(params_dtype)

    def _cb(
        k_np: np.ndarray,
        b_np: np.ndarray,
        d_np: np.ndarray,
        p_np: np.ndarray,
        br_np: np.ndarray,
        bt_np: np.ndarray,
        bv_np: np.ndarray,
        ba_np: np.ndarray,
        bj_np: np.ndarray,
    ):
        bar_delta, bar_params = _core.vjp_se3_jets_from_tangent(
            degree,
            _as_c_f64(k_np),
            _as_c_f64(b_np),
            _as_c_f64(d_np),
            _as_c_f64(p_np),
            max_order,
            _as_c_f64(br_np),
            _as_c_f64(bt_np),
            _as_c_f64(bv_np),
            _as_c_f64(ba_np),
            _as_c_f64(bj_np),
            left=left,
        )
        return (
            np.ascontiguousarray(bar_delta, dtype=np_delta_dtype),
            np.ascontiguousarray(bar_params, dtype=np_params_dtype),
        )

    result_shapes = (
        jax.ShapeDtypeStruct((n, 6), delta_dtype),
        jax.ShapeDtypeStruct((m,), params_dtype),
    )
    bar_delta, bar_params = jax.pure_callback(
        _cb,
        result_shapes,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        bar_rot,
        bar_trans,
        bar_vel,
        bar_acc,
        bar_jerk,
        vmap_method="sequential",
    )
    return (jnp.zeros_like(knots), jnp.zeros_like(base_ctrl_qt), bar_delta, bar_params)


_se3_jets_impl.defvjp(_se3_jets_fwd, _se3_jets_bwd)


def _batched(fn, degree, k, b, d, u, order, side, frame):
    k, b, d, u = map(jnp.asarray, (k, b, d, u))
    batch = b.shape[0] if b.ndim == 3 else d.shape[0]
    axes = (
        0 if k.ndim == 2 else None,
        0 if b.ndim == 3 else None,
        0 if d.ndim == 3 else None,
        0 if u.ndim >= 2 and u.shape[0] == batch else None,
    )
    return jax.vmap(
        lambda k, b, d, u: fn(degree, k, b, d, u, order, side=side, frame=frame),
        in_axes=axes,
    )(k, b, d, u)


def _evaluate(degree, k, b, d, u, order, left):
    def cpu(k, b, d, u):
        if d.shape[-1] == 3:
            return _so3_jets_impl(degree, k, b, d, u, order, left)
        return _se3_jets_impl(degree, k, b, d, u, order, left)

    return _jax_cuda.dispatch(
        cpu, partial(_jax_cuda.spline, degree, order, left), k, b, d, u
    )


def eval_so3_jets(
    degree: int,
    knots: Any,
    base_ctrl_q: Any,
    delta_ctrl: Any = None,
    params: Any = None,
    max_order: int = 3,
    *,
    s_query=None,
    side: str = "right",
    frame: jets.Frame = "body",
) -> SO3Jets3:
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if delta_ctrl is None:
        delta_ctrl = jnp.zeros_like(jnp.asarray(base_ctrl_q)[..., 1:])
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if jnp.ndim(base_ctrl_q) == 3 or jnp.ndim(delta_ctrl) == 3:
        return _batched(
            eval_so3_jets,
            degree,
            knots,
            base_ctrl_q,
            delta_ctrl,
            params,
            max_order,
            side,
            frame,
        )
    delta_arr = _as_real_float_array(delta_ctrl)
    params_arr = _as_real_float_array(params)
    base_ctrl_q, local_delta = _groups.local_coordinates(
        jnp, so3_rplus(base_ctrl_q, delta_arr), jax.lax.stop_gradient
    )
    values = _evaluate(
        int(degree),
        jnp.asarray(knots),
        jnp.asarray(base_ctrl_q),
        local_delta.astype(delta_arr.dtype),
        params_arr.reshape(-1),
        int(max_order),
        side == "left",
    )

    values = tuple(x.reshape(params_arr.shape + x.shape[1:]) for x in values)
    return jets.transform(values, max_order, frame, jnp.cross, jnp.concatenate)


def eval_se3_jets(
    degree: int,
    knots: Any,
    base_ctrl_qt: Any,
    delta_ctrl: Any = None,
    params: Any = None,
    max_order: int = 3,
    *,
    s_query=None,
    side: str = "right",
    frame: jets.Frame = "body",
) -> SE3Jets3:
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if delta_ctrl is None:
        delta_ctrl = jnp.zeros_like(jnp.asarray(base_ctrl_qt)[..., 1:])
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if jnp.ndim(base_ctrl_qt) == 3 or jnp.ndim(delta_ctrl) == 3:
        return _batched(
            eval_se3_jets,
            degree,
            knots,
            base_ctrl_qt,
            delta_ctrl,
            params,
            max_order,
            side,
            frame,
        )
    delta_arr = _as_real_float_array(delta_ctrl)
    params_arr = _as_real_float_array(params)
    base_ctrl_qt, local_delta = _groups.local_coordinates(
        jnp, se3_rplus(base_ctrl_qt, delta_arr), jax.lax.stop_gradient
    )
    values = _evaluate(
        int(degree),
        jnp.asarray(knots),
        jnp.asarray(base_ctrl_qt),
        local_delta.astype(delta_arr.dtype),
        params_arr.reshape(-1),
        int(max_order),
        side == "left",
    )

    values = tuple(x.reshape(params_arr.shape + x.shape[1:]) for x in values)
    return jets.transform(values, max_order, frame, jnp.cross, jnp.concatenate)


def _group(width, *args):
    arrays = tuple(map(_as_real_float_array, args))
    if arrays[-1].shape[-1] != width or (
        len(args) == 2 and arrays[0].shape[-1] != width + 1
    ):
        raise ValueError("Invalid pose or tangent dimension")
    op = _groups.exp if len(args) == 1 else _groups.plus
    return _jax_cuda.dispatch(
        lambda *xs: op(jnp, *xs, width), partial(_jax_cuda.group, width), *arrays
    )


def so3_exp(omega):
    return _group(3, omega)


def so3_rplus(base_quat, omega):
    return _group(3, base_quat, omega)


def se3_exp(xi):
    return _group(6, xi)


def se3_rplus(base_pose, xi):
    return _group(6, base_pose, xi)


def split_se3_rplus(base_pose, xi):
    return _groups.plus(
        jnp, _as_real_float_array(base_pose), _as_real_float_array(xi), 6, True
    )


def rot6d_to_quat(rot6d):
    return _groups.rot6d(jnp, _as_real_float_array(rot6d), _quat)


def _quat(r):
    a, b, c, d, e, f, g, h, i = jnp.moveaxis(r.reshape(r.shape[:-2] + (9,)), -1, 0)
    rows = jnp.stack(
        [
            jnp.stack(row, -1)
            for row in (
                (1 + a + e + i, h - f, c - g, d - b),
                (h - f, 1 + a - e - i, b + d, c + g),
                (c - g, b + d, 1 - a + e - i, f + h),
                (d - b, c + g, f + h, 1 - a - e + i),
            )
        ],
        -2,
    )
    idx = jnp.argmax(jnp.diagonal(rows, axis1=-2, axis2=-1), axis=-1)
    q = jnp.take_along_axis(rows, idx[..., None, None], axis=-2)[..., 0, :]
    return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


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
):
    if s_query is not None:
        if params is not None:
            raise TypeError("Pass only one query array")
        params = s_query
    if params is None:
        raise TypeError("Missing query array")
    if delta_ctrl is None:
        delta_ctrl = jnp.zeros_like(jnp.asarray(base_ctrl_qt)[..., 1:])
    knots, base_ctrl_qt, delta_ctrl, params = map(
        jnp.asarray, (knots, base_ctrl_qt, delta_ctrl, params)
    )
    if delta_ctrl.ndim == 3 or base_ctrl_qt.ndim == 3:
        return _batched(
            split_se3_eval_jets,
            degree,
            knots,
            base_ctrl_qt,
            delta_ctrl,
            params,
            max_order,
            side,
            frame,
        )
    if base_ctrl_qt.shape[-1] != 7 or delta_ctrl.shape[-1] != 6:
        raise ValueError(
            "Expected poses with seven components and six-component tangents"
        )
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    rotation = eval_so3_jets(
        degree,
        knots,
        base_ctrl_qt[..., :4],
        delta_ctrl[..., 3:],
        params,
        max_order,
        side=side,
    )
    lead = rotation[0].shape[:-2]
    dtype = rotation[0].dtype
    work = jnp.float64 if jax.config.jax_enable_x64 else dtype
    ctrl = jnp.asarray(base_ctrl_qt[..., 4:], work) + jnp.asarray(
        delta_ctrl[..., :3], work
    )
    k = jnp.asarray(knots, work)
    u = jnp.asarray(params, work).reshape(-1)
    if side == "left":
        k, ctrl, u = -jnp.flip(k, (-1,)), jnp.flip(ctrl, (-2,)), -u
    translation = _jax_cuda.dispatch(
        lambda k, x, u: jets.translation_jets(jnp, degree, k, x, u, max_order),
        lambda k, x, u: _jax_cuda.spline(degree, max_order, False, k, None, x, u),
        k,
        ctrl,
        u,
    )
    translation = tuple(x.astype(dtype).reshape(lead + (3,)) for x in translation)
    if side == "left":
        t, v, a, j = translation
        translation = (t, -v, a, -j)
    result = jets.combine(
        rotation[:4],
        translation,
        max_order,
        frame,
        jnp.cross,
        jnp.concatenate,
        jnp.swapaxes,
    )
    return result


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
        **extra,
    )
    out = values[:5]
    if return_quat:
        q = _quat(values[0])
        out += (jnp.concatenate((jnp.where(q[..., :1] < 0, -q, q), values[1]), -1),)
    result = jets.chrono(out, return_jerk, return_quat)
    return result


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
]


def _log_map(target, width, base=None):
    args = (target,) if base is None else (base, target)
    arrays = tuple(map(_as_real_float_array, args))
    if any(x.shape[-1:] != (width + 1,) for x in arrays):
        raise ValueError("Invalid pose dimension")
    dtype = jnp.result_type(*arrays, jnp.float32)
    return _jax_cuda.dispatch(
        lambda *xs: _groups.log(jnp, *(x.astype(dtype) for x in reversed(xs))).astype(
            jnp.result_type(*xs)
        ),
        partial(_jax_cuda.group, width, log=True),
        *arrays,
    )


def split_se3_rminus(target, base):
    target, base = map(_as_real_float_array, (target, base))
    if target.shape[-1:] != (7,) or base.shape[-1:] != (7,):
        raise ValueError("Expected seven pose coordinates")
    dtype = jnp.result_type(target, base, jnp.float32)
    dp = target[..., 4:].astype(dtype) - base[..., 4:].astype(dtype)
    return jnp.concatenate((dp, so3_rminus(target[..., :4], base[..., :4])), -1).astype(
        jnp.result_type(target, base)
    )


def so3_log(q):
    return _log_map(q, 3)


def so3_rminus(target, base):
    return _log_map(target, 3, base)


def se3_log(pose):
    return _log_map(pose, 6)


def se3_rminus(target, base):
    return _log_map(target, 6, base)
