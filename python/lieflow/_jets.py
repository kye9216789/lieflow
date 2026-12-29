from typing import Any, Literal, NamedTuple

Frame = Literal["body", "spatial", "world"]


class SO3Jets3(NamedTuple):
    rot: Any
    vel: Any
    acc: Any
    jerk: Any


class SE3Jets3(NamedTuple):
    rot: Any
    trans: Any
    vel: Any
    acc: Any
    jerk: Any


class SO3PoseJets(NamedTuple):
    pose_quat: Any
    rot: Any
    vel: Any
    acc: Any
    jerk: Any


class SE3PoseJets(NamedTuple):
    pose_quat: Any
    rot: Any
    trans: Any
    vel: Any
    acc: Any
    jerk: Any


class ChronoPathSE3Jets(NamedTuple):
    rot: Any
    trans: Any
    xi_s: Any
    xi_ss: Any


class ChronoPathSE3JetsWithJerk(NamedTuple):
    rot: Any
    trans: Any
    xi_s: Any
    xi_ss: Any
    xi_sss: Any


class ChronoPathSE3JetsWithQuat(NamedTuple):
    rot: Any
    trans: Any
    xi_s: Any
    xi_ss: Any
    pose_quat: Any


class ChronoPathSE3JetsFull(NamedTuple):
    rot: Any
    trans: Any
    xi_s: Any
    xi_ss: Any
    xi_sss: Any
    pose_quat: Any


def chrono(values, jerk, quat):
    if jerk:
        return (
            ChronoPathSE3JetsFull(*values)
            if quat
            else ChronoPathSE3JetsWithJerk(*values)
        )
    if quat:
        return ChronoPathSE3JetsWithQuat(*values[:4], values[5])
    return ChronoPathSE3Jets(*values[:4])


def rotate(r, x):
    return (r @ x[..., None])[..., 0]


def transform(values, order, frame, cross, cat):
    if frame not in ("body", "spatial", "world"):
        raise ValueError("frame must be body, spatial or world")
    se = len(values) == 5
    cls = SE3Jets3 if se else SO3Jets3
    if frame == "body" or order == 0:
        return cls(*values)
    r = values[0]
    v, a, j = values[-3:]
    w, dw, ddw = (x[..., -3:] for x in (v, a, j))
    omega = rotate(r, w)
    alpha = rotate(r, dw)
    beta = rotate(r, ddw + cross(w, dw)) if order == 3 else ddw
    if not se:
        return SO3Jets3(r, omega, alpha, beta)
    p = values[1]
    b, db, ddb = (x[..., :3] for x in (v, a, j))
    dp = rotate(r, b)
    ddp = rotate(r, db + cross(w, b)) if order >= 2 else db
    dddp = (
        rotate(r, ddb + cross(dw, b) + 2 * cross(w, db) + cross(w, cross(w, b)))
        if order == 3
        else ddb
    )
    if frame == "spatial":
        if order == 3:
            dddp = dddp - cross(beta, p) - 2 * cross(alpha, dp) - cross(omega, ddp)
        if order >= 2:
            ddp = ddp - cross(alpha, p) - cross(omega, dp)
        dp = dp - cross(omega, p)
    return SE3Jets3(
        r, p, cat((dp, omega), -1), cat((ddp, alpha), -1), cat((dddp, beta), -1)
    )


def translation_jets(xp, p, knots, ctrl, params, order):
    k = knots[..., None, :]
    u = params[..., None]
    end = k[..., -p - 1 : -p]
    left, right = k[..., :-1], k[..., 1:]
    active = xp.where(u == end, (left < u) & (u <= right), (left <= u) & (u < right))
    basis = xp.where(active, xp.ones_like(left), xp.zeros_like(left))
    rows = [basis] + [xp.zeros_like(basis) for _ in range(order)]
    for d in range(1, p + 1):
        span = k[..., d:] - k[..., :-d]
        inv = xp.where(
            span == 0,
            xp.zeros_like(span),
            1 / xp.where(span == 0, xp.ones_like(span), span),
        )
        scaled = [row * inv for row in rows]
        rows = [
            (u - k[..., : -d - 1]) * scaled[0][..., :-1]
            + (k[..., d + 1 :] - u) * scaled[0][..., 1:]
        ]
        rows.extend(d * (row[..., :-1] - row[..., 1:]) for row in scaled[:-1])
    out = [row @ ctrl for row in rows]
    return (*out, *(xp.zeros_like(out[0]) for _ in range(3 - order)))


def combine(rotation, translation, order, frame, cross, cat, transpose):
    r, w, dw, ddw = rotation
    p, dp, ddp, dddp = translation
    if frame == "world":
        angular = transform(rotation, order, frame, cross, cat)
        return SE3Jets3(
            r,
            p,
            cat((dp, angular.vel), -1),
            cat((ddp, angular.acc), -1),
            cat((dddp, angular.jerk), -1),
        )
    rt = transpose(r, -1, -2)
    v = rotate(rt, dp)
    a = rotate(rt, ddp) - cross(w, v) if order >= 2 else ddp
    j = (
        rotate(rt, dddp) - cross(dw, v) - 2 * cross(w, a) - cross(w, cross(w, v))
        if order == 3
        else dddp
    )
    body = (r, p, cat((v, w), -1), cat((a, dw), -1), cat((j, ddw), -1))
    return transform(body, order, frame, cross, cat)
