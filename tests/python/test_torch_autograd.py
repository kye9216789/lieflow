import numpy as np
import pytest
import torch

import lieflow
from lieflow.torch import chronopath_se3_jets, eval_se3_jets, eval_so3_jets, mask_where


def _build_knots(kind: str, degree: int, num_ctrl: int) -> np.ndarray:
    if kind == "clamped":
        return lieflow.uniform_clamped_knots(degree, num_ctrl)
    if kind == "open":
        return lieflow.uniform_open_knots(degree, num_ctrl, dt=0.45, t0=-0.5)
    num_interior = num_ctrl - degree - 1
    interior = np.cumsum(np.linspace(0.17, 0.31, num_interior))
    interior = interior / (interior[-1] + 0.23)
    return np.concatenate(
        [
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        ]
    )


@pytest.mark.parametrize("degree", [2, 3, 4])
@pytest.mark.parametrize("knot_kind", ["clamped", "open", "non_uniform"])
def test_torch_so3_gradcheck_all_outputs(degree, knot_kind):
    rng = np.random.default_rng(1000 + degree * 17 + len(knot_kind))
    num_ctrl = degree + 4
    knots_np = _build_knots(knot_kind, degree, num_ctrl)
    base_np = lieflow.so3_exp(rng.uniform(-0.6, 0.6, size=(num_ctrl, 3)))
    delta_np = rng.uniform(-0.35, 0.35, size=(num_ctrl, 3))
    lo, hi = float(knots_np[degree]), float(knots_np[num_ctrl])
    params_np = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), 4, dtype=np.float64)

    knots = torch.tensor(knots_np, dtype=torch.float64)
    base = torch.tensor(base_np, dtype=torch.float64)
    delta = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    params = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)

    def fn(d, u):
        return eval_so3_jets(degree, knots, base, d, u, max_order=3)

    assert torch.autograd.gradcheck(fn, (delta, params), eps=1e-6, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("degree", [2, 3, 4])
@pytest.mark.parametrize("knot_kind", ["clamped", "open", "non_uniform"])
def test_torch_se3_gradcheck_all_outputs(degree, knot_kind):
    rng = np.random.default_rng(2000 + degree * 19 + len(knot_kind))
    num_ctrl = degree + 4
    knots_np = _build_knots(knot_kind, degree, num_ctrl)
    base_np = lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6)))
    delta_np = rng.uniform(-0.3, 0.3, size=(num_ctrl, 6))
    lo, hi = float(knots_np[degree]), float(knots_np[num_ctrl])
    params_np = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), 4, dtype=np.float64)

    knots = torch.tensor(knots_np, dtype=torch.float64)
    base = torch.tensor(base_np, dtype=torch.float64)
    delta = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    params = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)

    def fn(d, u):
        return eval_se3_jets(degree, knots, base, d, u, max_order=3)

    assert torch.autograd.gradcheck(fn, (delta, params), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_torch_jvp_parity_so3_and_se3():
    rng = np.random.default_rng(3001)
    degree = 3
    num_ctrl = 7
    knots = torch.tensor(lieflow.uniform_clamped_knots(degree, num_ctrl), dtype=torch.float64)
    params = torch.tensor([0.12, 0.39, 0.67, 0.89], dtype=torch.float64)
    d_params = torch.tensor([0.21, -0.17, 0.33, -0.09], dtype=torch.float64)

    base_so3 = torch.tensor(
        lieflow.so3_exp(rng.uniform(-0.6, 0.6, size=(num_ctrl, 3))), dtype=torch.float64
    )
    delta_so3 = torch.tensor(rng.uniform(-0.3, 0.3, size=(num_ctrl, 3)), dtype=torch.float64)
    d_delta_so3 = torch.tensor(rng.uniform(-0.4, 0.4, size=(num_ctrl, 3)), dtype=torch.float64)

    def fn_so3(d, u):
        return eval_so3_jets(degree, knots, base_so3, d, u, max_order=3)

    out_so3, jvp_so3 = torch.func.jvp(fn_so3, (delta_so3, params), (d_delta_so3, d_params))
    h = 1e-6
    p_so3 = fn_so3(delta_so3 + h * d_delta_so3, params + h * d_params)
    m_so3 = fn_so3(delta_so3 - h * d_delta_so3, params - h * d_params)
    for primal, analytic, plus, minus in zip(out_so3, jvp_so3, p_so3, m_so3):
        assert primal.shape == analytic.shape
        fd = (plus - minus) / (2.0 * h)
        torch.testing.assert_close(analytic, fd, atol=1e-6, rtol=1e-5)

    delta_so3_gc = delta_so3.clone().requires_grad_(True)
    params_so3_gc = params.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        fn_so3,
        (delta_so3_gc, params_so3_gc),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
        check_forward_ad=True,
        check_backward_ad=False,
    )

    base_se3 = torch.tensor(
        lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6))), dtype=torch.float64
    )
    delta_se3 = torch.tensor(rng.uniform(-0.3, 0.3, size=(num_ctrl, 6)), dtype=torch.float64)
    d_delta_se3 = torch.tensor(rng.uniform(-0.4, 0.4, size=(num_ctrl, 6)), dtype=torch.float64)

    def fn_se3(d, u):
        return eval_se3_jets(degree, knots, base_se3, d, u, max_order=3)

    out_se3, jvp_se3 = torch.func.jvp(fn_se3, (delta_se3, params), (d_delta_se3, d_params))
    p_se3 = fn_se3(delta_se3 + h * d_delta_se3, params + h * d_params)
    m_se3 = fn_se3(delta_se3 - h * d_delta_se3, params - h * d_params)
    for primal, analytic, plus, minus in zip(out_se3, jvp_se3, p_se3, m_se3):
        assert primal.shape == analytic.shape
        fd = (plus - minus) / (2.0 * h)
        torch.testing.assert_close(analytic, fd, atol=1e-6, rtol=1e-5)

    delta_se3_gc = delta_se3.clone().requires_grad_(True)
    params_se3_gc = params.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        fn_se3,
        (delta_se3_gc, params_se3_gc),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
        check_forward_ad=True,
        check_backward_ad=False,
    )


def test_torch_fp32_parity_and_create_graph_rejection_and_chronopath():
    rng = np.random.default_rng(4001)
    degree = 3
    num_ctrl = 7
    knots_np = lieflow.uniform_clamped_knots(degree, num_ctrl)
    base_np = lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6)))
    delta_np = rng.uniform(-0.25, 0.25, size=(num_ctrl, 6))
    params_np = np.array([0.15, 0.42, 0.71, 0.88], dtype=np.float64)

    weights = [
        rng.uniform(-1.0, 1.0, size=(4, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
    ]

    d64 = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    u64 = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
    outs64 = eval_se3_jets(
        degree,
        torch.tensor(knots_np, dtype=torch.float64),
        torch.tensor(base_np, dtype=torch.float64),
        d64,
        u64,
        max_order=3,
    )
    loss64 = sum((o * torch.tensor(w, dtype=torch.float64)).sum() for o, w in zip(outs64, weights))
    loss64.backward()

    d32 = torch.tensor(delta_np, dtype=torch.float32, requires_grad=True)
    u32 = torch.tensor(params_np, dtype=torch.float32, requires_grad=True)
    outs32 = eval_se3_jets(
        degree,
        torch.tensor(knots_np, dtype=torch.float32),
        torch.tensor(base_np, dtype=torch.float32),
        d32,
        u32,
        max_order=3,
    )
    for o32, o64 in zip(outs32, outs64):
        assert o32.dtype == torch.float32
        assert o32.is_contiguous()
        torch.testing.assert_close(o32.double(), o64.detach(), atol=1e-4, rtol=1e-4)

    loss32 = sum((o * torch.tensor(w, dtype=torch.float32)).sum() for o, w in zip(outs32, weights))
    loss32.backward()
    assert d32.grad is not None and d32.grad.dtype == torch.float32
    assert u32.grad is not None and u32.grad.dtype == torch.float32
    assert d64.grad is not None and u64.grad is not None
    torch.testing.assert_close(d32.grad.double(), d64.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(u32.grad.double(), u64.grad, atol=1e-4, rtol=1e-4)

    d_cg = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    u_cg = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
    rot_cg, trans_cg, vel_cg, _, _ = eval_se3_jets(
        degree,
        torch.tensor(knots_np, dtype=torch.float64),
        torch.tensor(base_np, dtype=torch.float64),
        d_cg,
        u_cg,
        max_order=2,
    )
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(
            rot_cg.sum() + trans_cg.sum() + vel_cg.sum(),
            (d_cg, u_cg),
            create_graph=True,
        )

    base_so3 = torch.tensor(
        lieflow.so3_exp(rng.uniform(-0.4, 0.4, size=(num_ctrl, 3))), dtype=torch.float64
    )
    d_so3 = torch.tensor(
        rng.uniform(-0.2, 0.2, size=(num_ctrl, 3)), dtype=torch.float64, requires_grad=True
    )
    u_so3 = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
    rot_s, vel_s, _, _ = eval_so3_jets(
        degree, torch.tensor(knots_np, dtype=torch.float64), base_so3, d_so3, u_so3, max_order=1
    )
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(rot_s.sum() + vel_s.sum(), (d_so3, u_so3), create_graph=True)

    raw = torch.tensor([1.5, float("nan"), float("inf"), -2.0], dtype=torch.float64)
    mask = torch.tensor([True, False, False, True])
    masked = mask_where(mask, raw)
    assert torch.isfinite(masked).all()
    torch.testing.assert_close(masked, torch.tensor([1.5, 0.0, 0.0, -2.0], dtype=torch.float64))

    d_cp = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    u_cp = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
    rot_cp, trans_cp, xi_s, xi_ss = chronopath_se3_jets(
        degree,
        torch.tensor(knots_np, dtype=torch.float64),
        torch.tensor(base_np, dtype=torch.float64),
        d_cp,
        u_cp,
    )
    for t, expected_shape in [
        (rot_cp, (4, 3, 3)),
        (trans_cp, (4, 3)),
        (xi_s, (4, 6)),
        (xi_ss, (4, 6)),
    ]:
        assert t.shape == expected_shape
        assert t.is_contiguous()
    torch.testing.assert_close(rot_cp, outs64[0].detach(), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(trans_cp, outs64[1].detach(), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(xi_s, outs64[2].detach(), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(xi_ss, outs64[3].detach(), atol=1e-14, rtol=1e-14)

    assert torch.autograd.gradcheck(
        lambda d, u: chronopath_se3_jets(
            degree,
            torch.tensor(knots_np, dtype=torch.float64),
            torch.tensor(base_np, dtype=torch.float64),
            d,
            u,
        ),
        (d_cp, u_cp),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_torch_partial_output_unmaterialized_grads():
    rng = np.random.default_rng(4101)
    degree = 3
    num_ctrl = 7
    knots = torch.tensor(lieflow.uniform_clamped_knots(degree, num_ctrl), dtype=torch.float64)
    params = torch.tensor([0.18, 0.51, 0.83], dtype=torch.float64, requires_grad=True)

    base_so3 = torch.tensor(
        lieflow.so3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 3))), dtype=torch.float64
    )
    delta_so3 = torch.tensor(
        rng.uniform(-0.25, 0.25, size=(num_ctrl, 3)), dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda d, u: eval_so3_jets(degree, knots, base_so3, d, u, max_order=2)[1],
        (delta_so3, params),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    base_se3 = torch.tensor(
        lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6))), dtype=torch.float64
    )
    delta_se3 = torch.tensor(
        rng.uniform(-0.25, 0.25, size=(num_ctrl, 6)), dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda d, u: eval_se3_jets(degree, knots, base_se3, d, u, max_order=2)[2],
        (delta_se3, params),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_torch_chronopath_se3_jets_neg_view_jvp_and_nd_shapes():
    rng = np.random.default_rng(4201)
    degree = 3
    num_ctrl = 7
    knots = torch.tensor(lieflow.uniform_clamped_knots(degree, num_ctrl), dtype=torch.float64)
    base_se3 = torch.tensor(
        lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6))), dtype=torch.float64
    )
    delta_se3 = torch.tensor(rng.uniform(-0.25, 0.25, size=(num_ctrl, 6)), dtype=torch.float64)
    d_delta = torch.tensor(rng.uniform(-0.3, 0.3, size=(num_ctrl, 6)), dtype=torch.float64)

    neg_params = torch.tensor([-0.35j, -0.25j], dtype=torch.complex128).conj().imag
    assert neg_params.is_neg()
    d_neg_params = torch.tensor([0.19, -0.13], dtype=torch.float64)

    def fn(d, u):
        return chronopath_se3_jets(degree, knots, base_se3, d, u)

    out_neg, jvp_neg = torch.func.jvp(fn, (delta_se3, neg_params), (d_delta, d_neg_params))
    plain_params = neg_params.clone().resolve_neg()
    out_plain, jvp_plain = torch.func.jvp(fn, (delta_se3, plain_params), (d_delta, d_neg_params))
    for actual, expected in zip(out_neg, out_plain):
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    for actual, expected in zip(jvp_neg, jvp_plain):
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)

    u_scalar_np = 0.43
    ref_sc = chronopath_se3_jets(
        degree,
        knots,
        base_se3,
        delta_se3,
        torch.tensor([u_scalar_np], dtype=torch.float64),
    )
    d_sc = delta_se3.clone().requires_grad_(True)
    u_sc = torch.tensor(u_scalar_np, dtype=torch.float64, requires_grad=True)
    out_sc = chronopath_se3_jets(degree, knots, base_se3, d_sc, u_sc)
    for actual, expected, shape in zip(out_sc, ref_sc, [(3, 3), (3,), (6,), (6,)]):
        assert actual.shape == shape
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected[0], atol=1e-14, rtol=1e-14)
    assert torch.autograd.gradcheck(fn, (d_sc, u_sc), eps=1e-6, atol=1e-6, rtol=1e-5)

    u_2d_np = np.array([[0.12, 0.28, 0.44], [0.59, 0.73, 0.88]], dtype=np.float64)
    ref_2d = chronopath_se3_jets(
        degree,
        knots,
        base_se3,
        delta_se3,
        torch.tensor(u_2d_np.reshape(-1), dtype=torch.float64),
    )
    d_2d = delta_se3.clone().requires_grad_(True)
    u_2d = torch.tensor(u_2d_np, dtype=torch.float64, requires_grad=True)
    out_2d = chronopath_se3_jets(degree, knots, base_se3, d_2d, u_2d)
    for actual, expected, shape in zip(
        out_2d, ref_2d, [(2, 3, 3, 3), (2, 3, 3), (2, 3, 6), (2, 3, 6)]
    ):
        assert actual.shape == shape
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected.reshape(shape), atol=1e-14, rtol=1e-14)
    assert torch.autograd.gradcheck(fn, (d_2d, u_2d), eps=1e-6, atol=1e-6, rtol=1e-5)
