import math
import pytest
import torch
import lieflow.torch as lf
from lieflow import _core

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_core, "_cuda_group_tensors"),
    reason="CUDA build and GPU required",
)


def inputs():
    b = torch.tensor(
        [1.2, 0.1, -0.1, 0.2, 0.2, 0.1, 0.4], dtype=torch.double, device="cuda"
    ).repeat(5, 1)
    x = torch.linspace(-0.07, 0.08, 60, dtype=torch.double, device="cuda").reshape(
        2, 5, 6
    )
    u = torch.tensor([0.23, 0.78], device="cuda", dtype=torch.double)
    return tuple(t.requires_grad_() for t in (b, x, u))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_group_cuda(dtype):
    b, x, _ = inputs()
    x = x.detach()
    x[0, :4, 3:] = 0
    x[0, :4, 3] = x.new_tensor([0, 1e-8, 0.7, math.pi])
    for fn, args in [
        (lf.so3_exp, (x[..., 3:],)),
        (lf.se3_exp, (x,)),
        (lf.so3_rplus, (b[:, :4], x[..., 3:])),
        (lf.se3_rplus, (b, x)),
        (lf.split_se3_rplus, (b, x)),
        (lf.rot6d_to_quat, (b[:, 1:],)),
    ]:
        tensors = tuple(t.detach().to(dtype).requires_grad_() for t in args)
        result = fn(*tensors)
        expected = fn(*(t.cpu().double() for t in tensors))
        tol = 1e-12 if dtype == torch.float64 else 2e-5
        torch.testing.assert_close(result.cpu().double(), expected, atol=tol, rtol=tol)
        if dtype == torch.float64:
            assert torch.autograd.gradcheck(fn, tensors, fast_mode=True)
    assert lf.se3_exp(x[:0]).shape == (0, 5, 7)


def test_group_dispatch():
    b, x, _ = inputs()
    base = b.expand(2, -1, -1).contiguous().detach().requires_grad_()
    x = x.detach().clone().requires_grad_()
    op = torch.ops.lieflow.group.default
    torch.library.opcheck(op, (base, x))
    torch.library.opcheck(
        torch.ops.lieflow.group_vjp.default,
        (base.detach(), x.detach(), torch.ones_like(base)),
    )
    with pytest.raises(NotImplementedError):
        torch.func.jvp(lf.se3_exp, (x,), (torch.ones_like(x),))
    with torch.autograd.forward_ad.dual_level(), pytest.raises(NotImplementedError):
        lf.se3_exp(torch.autograd.forward_ad.make_dual(x, torch.ones_like(x)))
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(lf.se3_exp(x).sum(), x, create_graph=True)


@pytest.mark.parametrize("split", [True, False])
def test_policy_cuda(split):
    args = inputs()
    k = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], device="cuda", dtype=torch.double
    )
    plus = lf.split_se3_rplus if split else lf.se3_rplus
    jets = lf.chronopath_split_se3_jets if split else lf.chronopath_se3_jets

    def loss(b, x, u):
        y = jets(3, k, plus(b, x), s_query=u)
        return y.rot.sum() + y.trans.sum() + y.xi_s.sum() + y.xi_ss.sum()

    assert torch.autograd.gradcheck(loss, args, fast_mode=True)

    def shifted(b, x, u):
        return jets(3, k, b, x, u).xi_s.sum()

    assert torch.autograd.gradcheck(shifted, args, fast_mode=True)
    compiled = torch.compile(loss, fullgraph=True)
    torch.testing.assert_close(compiled(*args), loss(*args))
    compiled(*args).backward()
    reference = torch.autograd.grad(loss(*args), args)
    for arg, expected in zip(args, reference):
        torch.testing.assert_close(arg.grad, expected)

    def step():
        return torch.autograd.grad(loss(*args), args)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            ref = step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    for r, g in zip(ref, out):
        torch.testing.assert_close(g, r, atol=0, rtol=0)
    check_cupti(step)


def check_cupti(step, *required):
    from torch.profiler import profile, ProfilerActivity, record_function

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("policy_step"):
            step()
    events = prof.events()
    scope = next(e.time_range for e in events if e.name == "policy_step")
    names = [
        e.name.lower()
        for e in events
        if e.device_type == torch.autograd.DeviceType.CUDA
        or (e.time_range.start >= scope.start and e.time_range.end <= scope.end)
    ]
    for kernel in ("group_pose_kernel", *required):
        assert any(kernel in name for name in names), kernel
    assert not any(
        token in name
        for name in names
        for token in ("htod", "h2d", "dtoh", "d2h", "synchronize")
    )


def test_all_group_transforms():
    b, x, _ = inputs()

    def loss(b, x):
        return (
            lf.so3_exp(x[..., 3:]).sum()
            + lf.so3_rplus(b[:, :4], x[..., 3:]).sum()
            + lf.se3_exp(x).sum()
            + lf.se3_rplus(b, x).sum()
            + lf.split_se3_rplus(b, x).sum()
            + lf.rot6d_to_quat(b[:, 1:]).sum()
        )

    torch.testing.assert_close(torch.compile(loss, fullgraph=True)(b, x), loss(b, x))

    def step():
        return torch.autograd.grad(loss(b, x), (b, x))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            ref = step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    for r, g in zip(ref, out):
        torch.testing.assert_close(g, r, atol=0, rtol=0)
    check_cupti(step)


def assert_vjp_rejects_forward_ad(op, args, output=0):
    torch.library.opcheck(op, args)
    for i, arg in enumerate(args):
        if not isinstance(arg, torch.Tensor) or not arg.numel():
            continue

        def evaluate(value):
            return op(*args[:i], value, *args[i + 1 :])[output]

        tangent = torch.ones_like(arg)
        with pytest.raises(NotImplementedError, match="Forward-mode"):
            torch.func.jvp(evaluate, (arg,), (tangent,))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(arg, tangent)
            with pytest.raises(NotImplementedError, match="Forward-mode"):
                evaluate(dual)


@pytest.mark.parametrize("width", [3, 6])
@pytest.mark.parametrize("with_base", [False, True])
def test_direct_group_vjp_forward_ad(width, with_base):
    x = torch.linspace(0.1, 0.3, width, device="cuda", dtype=torch.double).reshape(
        1, width
    )
    bar = x.new_ones((1, width + 1))
    base = bar.clone() if with_base else x.new_empty(0)
    assert_vjp_rejects_forward_ad(
        torch.ops.lieflow.group_vjp.default, (base, x, bar), output=1
    )


@pytest.mark.parametrize("name", ["vjp", "left_vjp", "r3_vjp"])
def test_direct_spline_vjp_forward_ad(name):
    b, x, u = (t.detach() for t in inputs())
    k = x.new_tensor([[0, 0, 0, 0, 0.5, 1, 1, 1, 1]])
    u = u.expand(2, -1).contiguous()
    if name == "r3_vjp":
        args = (k, x[..., :3].contiguous(), u, 3, 2, x.new_ones((2, 2, 4, 3)))
    else:
        args = (k, b.unsqueeze(0), x, u, 3, 2, x.new_ones((2, 2, 34)))
    assert_vjp_rejects_forward_ad(getattr(torch.ops.lieflow, name).default, args)


@pytest.mark.parametrize(
    "fn", [lf.se3_eval_jets, lf.chronopath_se3_jets, lf.chronopath_split_se3_jets]
)
def test_left_se3(fn):
    b, x, u = inputs()
    k = b.new_tensor([0.0] * 4 + [0.5] + [1.0] * 4)

    def evaluate(delta, query):
        return fn(3, k, b, delta, query, side="left")[3]

    d = x[0].detach().requires_grad_()
    assert torch.autograd.gradcheck(evaluate, (d, u), fast_mode=True)
    expected = fn(3, k.cpu(), b.cpu(), d.cpu(), u.cpu(), side="left")[3]
    torch.testing.assert_close(
        torch.compile(evaluate, fullgraph=True)(d, u).cpu(), expected
    )
    with pytest.raises(ValueError):
        lf.split_se3_rminus(b, b.cpu())
