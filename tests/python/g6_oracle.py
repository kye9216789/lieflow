import mpmath as mp
import torch
import pytest
from g6_flow import poses


def _oracle(a, b, weights):
    def skew(v):
        x, y, z = v
        return mp.matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    def unit(q):
        return q / mp.norm(q)

    s, t = unit(a[:4]), unit(b[:4])
    u, v = s[1:], t[1:]
    scalar = mp.fdot(s, t)
    axis = t[0] * u - s[0] * v - skew(v) * u
    omega = (
        axis
        if not mp.norm(axis)
        else axis
        * (2 * mp.atan2(mp.norm(axis), abs(scalar)) * mp.sign(scalar) / mp.norm(axis))
    )
    theta = mp.norm(omega)
    rot = mp.eye(3) + 2 * t[0] * skew(v) + 2 * skew(v) ** 2
    jac = mp.eye(3)
    if theta:
        jac += (1 - mp.cos(theta)) / theta**2 * skew(omega) + (
            theta - mp.sin(theta)
        ) / theta**3 * skew(omega) ** 2
    rho = mp.lu_solve(jac, rot.T * (a[4:] - b[4:]))
    return mp.fdot(weights, list(rho) + list(omega))


def check_high_precision(lt, device):
    weights = [1.25, -2.0, 0.31, 0.6, 1.1, -0.7]
    x = torch.tensor(poses(), device=device, requires_grad=True)
    y = torch.tensor(
        [[1.4, 0, 0, 0, 0.1, -0.2, 0.3]] * len(x),
        dtype=x.dtype,
        device=device,
        requires_grad=True,
    )
    grads = torch.autograd.grad(
        lt.se3_rminus(x, y), (x, y), x.new_tensor(weights).expand(len(x), 6)
    )
    maximum = 0.0
    with mp.workdps(80):
        h = mp.mpf("1e-24")
        for i, (a, b) in enumerate(zip(x.tolist(), y.tolist())):
            args = [mp.matrix(a), mp.matrix(b)]
            for point, grad in zip(args, grads):
                for j in range(7):
                    old = point[j]
                    point[j] = old + h
                    hi = _oracle(*args, weights)
                    point[j] = old - h
                    lo = _oracle(*args, weights)
                    point[j] = old
                    ref = float((hi - lo) / (2 * h))
                    actual = grad[i, j].item()
                    maximum = max(maximum, abs(actual - ref))
                    assert actual == pytest.approx(ref, abs=3e-13, rel=3e-13)
    return maximum
