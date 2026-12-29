from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lieflow import _core


def _as_c_f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _promote_real_float_dtype(*arrays: jax.Array) -> jnp.dtype:
    default_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    promoted = jnp.result_type(*arrays)
    if jnp.issubdtype(promoted, jnp.floating):
        return promoted
    return default_dtype


@partial(jax.custom_vjp, nondiff_argnums=(0, 5))
def _so3_jets_impl(
    degree: int,
    knots: jax.Array,
    base_ctrl_q: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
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
):
    out = _so3_jets_impl(degree, knots, base_ctrl_q, delta_ctrl, params, max_order)
    return out, (knots, base_ctrl_q, delta_ctrl, params)


def _so3_jets_bwd(
    degree: int,
    max_order: int,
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


@partial(jax.custom_vjp, nondiff_argnums=(0, 5))
def _se3_jets_impl(
    degree: int,
    knots: jax.Array,
    base_ctrl_qt: jax.Array,
    delta_ctrl: jax.Array,
    params: jax.Array,
    max_order: int,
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
):
    out = _se3_jets_impl(degree, knots, base_ctrl_qt, delta_ctrl, params, max_order)
    return out, (knots, base_ctrl_qt, delta_ctrl, params)


def _se3_jets_bwd(
    degree: int,
    max_order: int,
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


def eval_so3_jets(
    degree: int,
    knots: Any,
    base_ctrl_q: Any,
    delta_ctrl: Any,
    params: Any,
    max_order: int = 3,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    delta_arr = jnp.asarray(delta_ctrl)
    params_arr = jnp.asarray(params)
    float_dtype = _promote_real_float_dtype(delta_arr, params_arr)
    if not jnp.issubdtype(delta_arr.dtype, jnp.floating):
        delta_arr = delta_arr.astype(float_dtype)
    if not jnp.issubdtype(params_arr.dtype, jnp.floating):
        params_arr = params_arr.astype(float_dtype)
    return _so3_jets_impl(
        int(degree),
        jnp.asarray(knots),
        jnp.asarray(base_ctrl_q),
        delta_arr,
        params_arr,
        int(max_order),
    )


def eval_se3_jets(
    degree: int,
    knots: Any,
    base_ctrl_qt: Any,
    delta_ctrl: Any,
    params: Any,
    max_order: int = 3,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    delta_arr = jnp.asarray(delta_ctrl)
    params_arr = jnp.asarray(params)
    float_dtype = _promote_real_float_dtype(delta_arr, params_arr)
    if not jnp.issubdtype(delta_arr.dtype, jnp.floating):
        delta_arr = delta_arr.astype(float_dtype)
    if not jnp.issubdtype(params_arr.dtype, jnp.floating):
        params_arr = params_arr.astype(float_dtype)
    return _se3_jets_impl(
        int(degree),
        jnp.asarray(knots),
        jnp.asarray(base_ctrl_qt),
        delta_arr,
        params_arr,
        int(max_order),
    )


def chronopath_se3_jets(
    degree: int,
    knots: Any,
    base_ctrl_qt: Any,
    delta_ctrl: Any,
    params: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rot, trans, xi_s, xi_ss, _ = eval_se3_jets(
        degree,
        knots,
        base_ctrl_qt,
        delta_ctrl,
        params,
        max_order=2,
    )
    return (rot, trans, xi_s, xi_ss)


__all__ = [
    "chronopath_se3_jets",
    "eval_se3_jets",
    "eval_so3_jets",
]
