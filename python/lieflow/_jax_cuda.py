from functools import cache
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from . import _core


@cache
def _register():
    import ctypes

    libraries = []
    for root in sys.path:
        if root:
            for path in Path(root).glob("nvidia/*/lib/libnvrtc.so.*"):
                try:
                    libraries.append(ctypes.CDLL(str(path)))
                    break
                except OSError:
                    continue
        if libraries:
            break
    for name, capsule in _core._cuda_xla_ffi_targets().items():
        jax.ffi.register_ffi_target(
            name,
            dict(initialize=capsule, execute=capsule),
            platform="CUDA",
            api_version=1,
        )
    return libraries


def dispatch(cpu, gpu, *args):
    if not hasattr(_core, "_cuda_xla_ffi_targets") or not hasattr(jax, "ffi"):
        return cpu(*args)
    return jax.lax.platform_dependent(*args, cuda=gpu, default=cpu)


def _call(name, inputs, outputs, status_shape, **attrs):
    _register()
    shapes = [jax.ShapeDtypeStruct(shape, inputs[0].dtype) for shape in outputs]
    shapes.append(jax.ShapeDtypeStruct(status_shape, jnp.int32))
    call = jax.ffi.ffi_call("lieflow_cuda_" + name, shapes, vmap_method="broadcast_all")
    *values, status = call(*inputs, **{k: np.int32(v) for k, v in attrs.items()})
    return values, status


def _checked(value, status, dtype):
    y = value.astype(dtype)
    return jnp.where((status == 0) & jnp.isfinite(y), y, jnp.nan)


def group(width, *args, log=False):
    name = "group_log" if log else "group"
    cols = width if log else width + 1
    dtype = jnp.result_type(*args)
    work = jnp.promote_types(dtype, jnp.float32)
    lead = jnp.broadcast_shapes(*(x.shape[:-1] for x in args))
    inputs = tuple(
        jnp.broadcast_to(x.astype(work), lead + (x.shape[-1],)).reshape(-1, x.shape[-1])
        for x in args
    )
    n = inputs[-1].shape[0]
    attrs = dict(has_base=len(args) - 1, width=width)

    @jax.custom_vjp
    def apply(*xs):
        (y,), status = _call(name + "_fwd", xs, [(n, cols)], (n,), **attrs)
        return _checked(y, status[:, None], dtype)

    def backward(xs, bar):
        grads, status = _call(
            name + "_vjp",
            (*xs, bar.astype(work)),
            [x.shape for x in reversed(xs)],
            (n,),
            **attrs,
        )
        return tuple(_checked(g, status[:, None], work) for g in reversed(grads))

    apply.defvjp(lambda *xs: (apply(*xs), xs), backward)
    return apply(*inputs).reshape(lead + (cols,))


def spline(p, order, left, k, b, d, u):
    r3 = b is None
    n, width = d.shape
    m = u.size
    name = "r3_jets" if r3 else "left_jets" if left else "jets"
    dtype = jnp.result_type(d, u)
    work = jnp.promote_types(dtype, jnp.float32)
    inputs = (k, d, u) if r3 else (k, b, d, u)
    scratch = [] if r3 else [(n, 7), (n - 1, 6)]
    attrs = dict(degree=p, max_order=order, width=width)

    @jax.custom_vjp
    def apply(*xs):
        values, status = _call(
            name + "_fwd", xs, [(m, 12 if r3 else 34), *scratch], (1,), **attrs
        )
        return _checked(values[0], status, dtype)

    def backward(xs, bar):
        outputs = [d.shape, u.shape, *scratch]
        if not r3:
            outputs.append(d.shape)
        grads, status = _call(
            name + "_vjp", (*xs, bar.astype(work)), outputs, (1,), **attrs
        )
        return (None,) * (len(xs) - 2) + tuple(
            _checked(g, status, work) for g in grads[:2]
        )

    apply.defvjp(lambda *xs: (apply(*xs), xs), backward)
    y = apply(*(x.astype(work) for x in inputs))
    if r3:
        return tuple(y[:, i : i + 3] for i in range(0, 12, 3))
    pose = (y[:, :9].reshape(m, 3, 3),)
    if width == 6:
        pose += (y[:, 9:12],)
    return pose + tuple(y[:, end - width : end] for end in (18, 24, 30))
