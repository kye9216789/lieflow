from __future__ import annotations


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def _stop(xp, x):
    if xp.__name__ == "torch":
        return x.detach()
    if xp.__name__ == "numpy":
        return x
    from jax.lax import stop_gradient

    return stop_gradient(x)


def _scale(xp, x):
    return xp.amax(xp.abs(_stop(xp, x)), -1, keepdims=True)


def unit(xp, x):
    scaled = x / _scale(xp, x)
    return scaled / xp.sqrt(dot(scaled, scaled))


def cross(xp, a, b):
    if xp.__name__ == "numpy":
        return xp.cross(a, b)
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
    if xp.__name__ == "torch":
        scaled = w / safe_scale
    else:
        factor = xp.where(safe_scale > xp.finfo(w.dtype).max / 8, 0.125, 1.0)
        ratio = (w * factor) / (safe_scale * factor)
        correction = xp.where(xp.abs(w) == safe_scale, xp.sign(w) - ratio, 0.0)
        scaled = ratio + _stop(xp, correction)
    length = xp.sqrt(xp.where(small, xp.ones_like(scale), dot(scaled, scaled)))
    axis = scaled / length
    norm_secant = (scaled + _stop(xp, scaled)) / (length + _stop(xp, length))
    t = _stop(xp, safe_scale * length) + dot(w - _stop(xp, w), norm_secant)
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


def log(xp, target, base=None, split=False):
    q = unit(xp, target[..., :4])
    p = target[..., 4:]
    if base is not None:
        b = unit(xp, base[..., :4])
        inv = xp.concatenate((b[..., :1], -b[..., 1:]), -1)
        q = unit(xp, multiply(xp, inv, q))
        p = p - base[..., 4:]
        if not split and target.shape[-1] == 7:
            p = rotate(xp, inv, p)
    q = xp.where(q[..., :1] < 0, -q, q)
    w, v = q[..., :1], q[..., 1:]
    z = dot(v, v)
    small = z < (0.0001 if xp.finfo(q.dtype).bits == 64 else 0.01)
    one = xp.ones_like(w)
    local_w = xp.where(small, w, one)
    r2 = xp.where(small, z, xp.zeros_like(z)) / (local_w * local_w)
    near = (2 / local_w) * (1 + r2 * (-1 / 3 + r2 * (1 / 5 + r2 * (-1 / 7 + r2 / 9))))
    s = xp.sqrt(xp.where(small, one, z))
    theta = 2 * xp.arctan2(s, w)
    omega = xp.where(small, near, theta / s) * v
    if target.shape[-1] == 4:
        return omega
    if not split:
        t2 = dot(omega, omega)
        series = 1 / 12 + t2 * (1 / 720 + t2 * (1 / 30240 + t2 / 1209600))
        beta = xp.where(small, series, (1 - theta * w / (2 * s)) / (theta * theta))
        u = cross(xp, omega, p)
        p = p - 0.5 * u + beta * cross(xp, omega, u)
    return xp.concatenate((p, omega), -1)
