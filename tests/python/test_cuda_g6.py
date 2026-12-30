import pytest
import torch
import lieflow.torch as lf
from g6_flow import flow, poses
from test_cuda_g4 import assert_vjp_rejects_forward_ad, check_cupti, inputs


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "name", ["so3_log", "se3_log", "so3_rminus", "se3_rminus", "split_se3_rminus"]
)
def test_cuda_coordinates(dtype, name):
    d = 4 if name.startswith("so3") else 7
    op = getattr(lf, name)
    a = torch.tensor(poses()[:, :d], device="cuda", dtype=dtype)
    b = torch.eye(d, device="cuda", dtype=dtype)[0].expand_as(a)
    for args in [(a,)] if name.endswith("log") else [(a[None], b), (b, a[None])]:
        args = tuple(x.detach().clone().requires_grad_() for x in args)
        cpu = tuple(x.detach().cpu().requires_grad_() for x in args)
        actual, ref = op(*args), op(*cpu)
        tol = {torch.float64: 2e-12, torch.float32: 5e-5, torch.bfloat16: 0.02}[dtype]
        torch.testing.assert_close(actual.cpu(), ref, atol=tol, rtol=tol)
        bar = torch.linspace(-0.8, 1.2, ref.numel(), dtype=ref.dtype).reshape_as(ref)
        for x, y in zip(
            torch.autograd.grad(actual, args, bar.cuda()),
            torch.autograd.grad(ref, cpu, bar),
        ):
            torch.testing.assert_close(x.cpu(), y, atol=tol, rtol=tol)
        if dtype == torch.float64:
            assert torch.autograd.gradcheck(op, args, fast_mode=True)
    assert op(a[None][:0], *(() if name.endswith("log") else (b,))).shape == (
        0,
        len(a),
        d - 1,
    )


@pytest.mark.parametrize("d", [4, 7])
@pytest.mark.parametrize("base", [False, True])
def test_dispatch(d, base):
    x = torch.tensor(poses()[:, :d], device="cuda")
    b = x.clone() if base else x.new_empty(0)
    f = torch.ops.lieflow.group_log.default
    v = torch.ops.lieflow.group_log_vjp.default
    bar = torch.ones_like(x[:, :-1]).contiguous()
    assert_vjp_rejects_forward_ad(f, (b, x), 0)
    assert_vjp_rejects_forward_ad(v, (b, x, bar), 1)
    x.requires_grad_()
    torch.library.opcheck(f, (b, x))
    for y in (f(b, x)[0], v(b, x, bar)[1]):
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(y.sum(), x, create_graph=True)


@pytest.mark.parametrize("split", [False, True])
def test_flow(split):
    b, x, u = inputs()
    k = b.new_tensor([0.0] * 4 + [0.5] + [1.0] * 4)
    args = b, lf.se3_rplus(b, x[0]).detach().requires_grad_(), u

    def loss(*xs):
        return flow(lf, split, k, *xs)

    compiled = torch.compile(loss, fullgraph=True)
    ref = torch.autograd.grad(loss(*args), args)

    def step():
        return torch.autograd.grad(compiled(*args), args)

    for a, r in zip(step(), ref):
        torch.testing.assert_close(a, r)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            reference = step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        with torch.no_grad():
            args[0].add_(0.03125)
        reference = step()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    for a, r in zip(out, reference):
        torch.testing.assert_close(a, r, atol=0, rtol=0)
    check_cupti(step, "group_log_kernel", "group_log_vjp_kernel")


def test_high_precision():
    from g6_oracle import check_high_precision

    check_high_precision(lf, "cuda")


@pytest.mark.parametrize(
    "dtype,scale",
    [
        (torch.double, 1e-200),
        (torch.double, 1e200),
        (torch.float, 1e-30),
        (torch.float, 1e30),
    ],
)
def test_extreme(dtype, scale):
    a = torch.tensor(poses()[:, :4], device="cuda", dtype=dtype)

    def weighted(x, w):
        return torch.autograd.grad(lf.so3_log(x.requires_grad_()).sum() * w, x)[0]

    torch.testing.assert_close(weighted(a * scale, scale), weighted(a, 1.0))
