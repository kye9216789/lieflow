from __future__ import annotations


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def _stop(x):
    if hasattr(x, "detach"):
        return x.detach()
    from jax.lax import stop_gradient

    return stop_gradient(x)


def _scale(xp, x):
    return xp.amax(xp.abs(_stop(x)), -1, keepdims=True)


def unit(xp, x):
    scaled = x / _scale(xp, x)
    return scaled / xp.sqrt(dot(scaled, scaled))


def cross(xp, a, b):
    a, b = (
        xp.broadcast_tensors(a, b)
        if hasattr(xp, "broadcast_tensors")
        else xp.broadcast_arrays(a, b)
    )
    return xp.linalg.cross(a, b)


def multiply(xp, a, b):
    s, v = a[..., :1], a[..., 1:]
    t, w = b[..., :1], b[..., 1:]
    return xp.concatenate((s * t - dot(v, w), s * w + t * v + cross(xp, v, w)), -1)


def rotate(xp, q, v, inverse=False):
    w = -q[..., 1:] if inverse else q[..., 1:]
    return v + 2 * cross(xp, w, q[..., :1] * v + cross(xp, w, v))


def exp(xp, x, width):
    if x.shape[-1] != width:
        raise ValueError("Invalid tangent dimension")
    w = x[..., -3:]
    scale = _scale(xp, w)
    small = scale < 0.05
    local = xp.where(small, w, xp.zeros_like(w))
    z = dot(local, local)
    s = 0.5 + z * (-1 / 48 + z * (1 / 3840 + z * (-1 / 645120 + z * (1 / 185794560))))
    c = 1 + z * (-1 / 8 + z * (1 / 384 + z * (-1 / 46080 + z * (1 / 10321920))))
    safe_scale = xp.where(small, xp.ones_like(scale), scale)
    if hasattr(w, "detach"):
        scaled = w / safe_scale
    else:
        factor = xp.where(safe_scale > xp.finfo(w.dtype).max / 8, 0.125, 1.0)
        ratio = (w * factor) / (safe_scale * factor)
        correction = xp.where(xp.abs(w) == safe_scale, xp.sign(w) - ratio, 0.0)
        scaled = ratio + _stop(correction)
    length = xp.sqrt(xp.where(small, xp.ones_like(scale), dot(scaled, scaled)))
    axis = scaled / length
    norm_secant = (scaled + _stop(scaled)) / (length + _stop(length))
    t = _stop(safe_scale * length) + dot(w - _stop(w), norm_secant)
    sine, cosine = xp.sin(t / 2), xp.cos(t / 2)
    q = xp.concatenate(
        (xp.where(small, c, cosine), xp.where(small, s * local, sine * axis)), -1
    )
    if width == 3:
        return q
    v = x[..., :3]
    b = 1 / 6 + z * (-1 / 120 + z * (1 / 5040 + z * (-1 / 362880 + z * (1 / 39916800))))
    wv = cross(xp, local, v)
    near = v + (2 * s * s) * wv + b * cross(xp, local, wv)
    av = cross(xp, axis, v)
    far = (
        axis * dot(axis, v)
        - cross(xp, axis, av) * (2 * sine * cosine / t)
        + av * (2 * sine * sine / t)
    )
    return xp.concatenate((q, xp.where(small, near, far)), -1)


def plus(xp, base, x, width, split=False):
    if base.shape[-1] != width + 1 or x.shape[-1] != width:
        raise ValueError("Invalid pose or tangent dimension")
    q = unit(xp, base[..., :4])
    step = exp(xp, x[..., 3:], 3) if split else exp(xp, x, width)
    out = multiply(xp, q, step[..., :4])
    if width == 3:
        return out
    dp = x[..., :3] if split else rotate(xp, q, step[..., 4:])
    return xp.concatenate((out, base[..., 4:] + dp), -1)


def local_coordinates(xp, pose, stop):
    fixed = stop(pose)
    q = fixed[..., :4]
    scale = _scale(xp, q)
    dq = (pose[..., :4] - q) / scale
    q = q / scale
    w = (
        2
        * (
            q[..., :1] * dq[..., 1:]
            - dq[..., :1] * q[..., 1:]
            - cross(xp, q[..., 1:], dq[..., 1:])
        )
        / dot(q, q)
    )
    if pose.shape[-1] == 4:
        return fixed, w
    v = rotate(xp, unit(xp, q), pose[..., 4:] - fixed[..., 4:], True)
    return fixed, xp.concatenate((v, w), -1)


def rot6d(xp, x, quat):
    if x.shape[-1] != 6:
        raise ValueError("Expected six rotation coordinates")
    a = unit(xp, x[..., :3])
    b = x[..., 3:]
    b = unit(xp, b - dot(a, b) * a)
    return quat(xp.stack((a, b, cross(xp, a, b)), -1))
