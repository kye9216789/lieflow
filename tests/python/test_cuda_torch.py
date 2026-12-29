import itertools
import math
import pytest
import torch
from lieflow import _core
from lieflow.torch import (
    cuda_prewarm,
    split_se3_eval_jets,
    chronopath_split_se3_jets,
    eval_so3_jets,
    eval_se3_jets,
    chronopath_se3_jets,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_core, "_cuda_prewarm"),
    reason="CUDA build and GPU required",
)
F64 = torch.float64
F32 = torch.float32


def case(w=6, p=3, batch=2, n=8, m=5, independent=True, per_knots=True, dtype=F64):
    gen = torch.Generator().manual_seed(4090 + n + w + p)

    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=F64)

    base = rand(n, w + 1) * 0.1
    base[:, 0] += 1
    delta = rand(batch, n, w) * 0.08
    k = torch.arange(-p, n + 1, dtype=F64)
    u = torch.linspace(0.137, n - p - 0.171, m, dtype=F64)
    if independent:
        u = u + rand(batch, m).tanh() * 0.08
    if per_knots:
        k = k + rand(batch, n + p + 1).tanh() * 0.03
    return tuple(t.to(dtype) for t in (k, base, delta, u))


def run(data, p=3, order=3, device="cuda", fn=None):
    k, b, d, u = (t.to(device).detach() for t in data)
    d.requires_grad_()
    u.requires_grad_()
    if fn is None:
        fn = eval_se3_jets if d.size(-1) == 6 else eval_so3_jets
    out = fn(p, k, b, d, u, order)
    bars = tuple(torch.full_like(t, (j + 1) / 7) for j, t in enumerate(out))
    return tuple(t.detach() for t in out) + torch.autograd.grad(out, (d, u), bars)


def errors(a, b):
    return torch.stack(
        [(x.cpu().double() - y.cpu().double()).abs().max() for x, y in zip(a, b)]
    )


def test_matrix():
    cuda_prewarm(0)
    maxima = torch.zeros(3, dtype=F64)
    for args in itertools.product(
        (3, 6),
        (3, 4),
        (1, 64, 256),
        (8, 16),
        (16, 64, 128),
        (False, True),
        (False, True),
    ):
        data = case(*args)
        for order in range(4):
            e = errors(run(data, args[1], order), run(data, args[1], order, "cpu"))
            assert e.max() <= 1e-12, (args, order, e)
            maxima = torch.maximum(maxima, torch.stack((e[:-2].max(), *e[-2:])))
    print("FP64 forward/delta/time", maxima.tolist())


@pytest.mark.parametrize("w", [3, 6])
def test_gradcheck(w):
    k, b, d, u = (t.cuda() for t in case(w, n=5, m=2))
    fn = eval_se3_jets if w == 6 else eval_so3_jets
    assert torch.autograd.gradcheck(
        lambda x, y: fn(3, k, b, x, y),
        (d.requires_grad_(), u.requires_grad_()),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("w", [3, 6])
def test_angles(w):
    data = case(w, batch=4, dtype=F32)
    _, base, d, _ = data
    base.zero_()
    base[:, 0] = 1
    d.zero_()
    d[:, 2, -1] = torch.tensor([0, 1e-7, 1e-4, math.pi - 1e-3])
    for sample in (data, case(w, dtype=F32)):
        e = errors(run(sample), run(tuple(t.double() for t in sample), device="cpu"))
        print("FP32", w, e.tolist())
        assert e.max() <= 1e-4


def test_quat():
    data = case()

    def fn(p, k, b, d, u, order):
        return chronopath_se3_jets(p, k, b, d, u, return_jerk=True, return_quat=True)

    assert errors(run(data, fn=fn), run(data, device="cpu", fn=fn)).max() <= 1e-12


def test_bfloat16():
    data = case(dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = run(data)
    ref = run(tuple(t.double() for t in data), device="cpu")
    for got, expected in zip(result, ref):
        assert got.dtype == torch.bfloat16 and torch.isfinite(got).all()
        torch.testing.assert_close(got.cpu().double(), expected, atol=0.025, rtol=0.025)


def training(dtype, batch=8, m=16, split=False, check_status=False):
    k, b, d, u = (t.cuda() for t in case(batch=batch, n=16, m=m, dtype=dtype))
    d.requires_grad_()
    u.requires_grad_()

    def forward():
        if check_status:
            return chronopath_split_se3_jets(
                3, k, b, d, u, frame="spatial", return_jerk=True, return_status=True
            )[:-1]
        if split:
            return chronopath_split_se3_jets(
                3, k, b, d, u, frame="world", return_jerk=True, return_quat=True
            )
        return chronopath_se3_jets(3, k, b, d, u)

    def step():
        out = forward()
        return out + torch.autograd.grad(sum(t.square().mean() for t in out), (d, u))

    return forward, step, d, u


@pytest.mark.parametrize("dtype,tol", [(F64, 1e-12), (F32, 1e-5)])
def test_graph(dtype, tol):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _, step, d, u = training(dtype)
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        with torch.no_grad():
            d.mul_(0.8)
            u.add_(0.01)
        graph.replay()
        e = errors(actual, step())
        print("Graph", dtype, e.tolist())
        assert e.max() <= tol


def test_compile():
    sample = case()
    compiled = torch.compile(eval_se3_jets, fullgraph=True)
    e = errors(run(sample, fn=compiled), run(sample))
    print("fullgraph", e.tolist())
    assert e.max() <= 1e-12


@pytest.mark.parametrize(
    "split,check_status", [(False, False), (True, False), (True, True)]
)
def test_profiler(split, check_status):
    from torch.profiler import profile, ProfilerActivity, record_function

    _, step, _, _ = training(F32, 64, 64, split, check_status)
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("lf_training"):
            for _ in range(5):
                step()
    events = prof.events()
    scope = next(e.time_range for e in events if e.name == "lf_training")
    names = [
        e.name.lower()
        for e in events
        if e.device_type == torch.autograd.DeviceType.CUDA
        or (e.time_range.start >= scope.start and e.time_range.end <= scope.end)
    ]
    assert any("forward_jets_kernel" in e for e in names)
    assert any("backward_sample_vjp_kernel" in e for e in names)
    counts = [
        sum(any(x in e for x in group) for e in names)
        for group in (
            ("htod", "h2d"),
            ("dtoh", "d2h"),
            (
                "cudastreamsynchronize",
                "cudadevicesynchronize",
                "custreamsynchronize",
                "cuctxsynchronize",
            ),
        )
    ]
    from collections import Counter

    print(Counter(e.name for e in events if "memcpy" in e.name.lower()))
    print("CUPTI H2D D2H sync", counts)
    assert counts == [0, 0, 0]
    copies = [name for name in names if name.startswith("memcpy")]
    assert all("dtod" in name for name in copies)
    assert names.count("cudamemcpyasync") == len(copies)


def test_bench():
    for dtype, batch in itertools.product((F32, F64), (64, 256, 512)):
        forward, step, _, _ = training(dtype, batch, 64)
        for fn in (forward, step):
            for _ in range(10):
                fn()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(100):
                fn()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / 100
            print(dtype, batch, fn.__name__, ms, batch * 64 / ms / 1000)
            assert ms > 0


@pytest.mark.parametrize("p", range(1, 9))
def test_degree_and_endpoints(p):
    k, b, d, u = case(p=p, n=p + 4, independent=False, per_knots=False)
    k = k.clamp(0, 4)
    u[0], u[-1] = 0, 4
    data = k, b.expand(2, -1, -1).clone(), d, u
    actual, reference = run(data, p), run(data, p, device="cpu")
    e = errors(actual, reference)
    print("endpoint", p, e.tolist(), reference[-1].abs().max().item())
    assert e[:-1].max() <= 1e-12
    torch.testing.assert_close(
        actual[-1].cpu(),
        reference[-1],
        atol=1e-12,
        rtol=16 * torch.finfo(F64).eps if p > 4 else 0,
    )


def test_status_mask_and_shapes():
    k, b, d, u = (t.cuda() for t in case(independent=False, per_knots=False))
    d = d[0].requires_grad_()
    for shape in ((), (1, 1), (1, 1, 1)):
        out = chronopath_se3_jets(3, k, b.unsqueeze(0), d, u[:1].reshape(shape))
        assert out[0].shape == (*shape, 3, 3)
    u[0] = float("nan")
    u.requires_grad_()
    *out, status = eval_se3_jets(3, k, b, d, u, return_status=True)
    assert status.dtype == torch.uint32 and status.item() == (2 | 4)
    loss = sum(torch.where(t.isfinite(), t, 0).sum() for t in out)
    gd, gu = torch.autograd.grad(loss, (d, u))
    assert torch.isfinite(gd).all() and gu[0] == 0
    with pytest.raises(ValueError):
        eval_se3_jets(3, k[:-1], b, d, u)


@pytest.mark.parametrize(
    "p,knots", [(2, [-1, 0, 0, 1, 1, 2, 3]), (3, [-3, -2, -1, 0, 1, 1, 2, 3, 4])]
)
@pytest.mark.parametrize("width", [3, 6])
def test_repeated_right_endpoint(p, knots, width):
    _, base, d, _ = case(width, p, n=len(knots) - p - 1)
    data = torch.tensor(knots, dtype=F64), base, d, torch.ones(1, dtype=F64)
    assert errors(run(data, p), run(data, p, device="cpu")).max() <= 1e-12


def test_excess_multiplicity():
    _, b, d, _ = case(n=5)
    k = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1], device="cuda", dtype=F64)
    *_, status = eval_se3_jets(3, k, b.cuda(), d.cuda(), k[4:5], return_status=True)
    assert status.item() & 2


@pytest.mark.parametrize(
    "fn,width", [(eval_so3_jets, 3), (eval_se3_jets, 6), (chronopath_se3_jets, 6)]
)
def test_unsupported_ad(fn, width):
    k, b, d, u = (t.cuda() for t in case(width))
    with pytest.raises(NotImplementedError):
        torch.func.jvp(
            lambda x, y: fn(3, k, b, x, y),
            (d, u),
            (torch.ones_like(d), torch.ones_like(u)),
        )
    d.requires_grad_()
    u.requires_grad_()
    loss = fn(3, k, b, d, u)[0].sum()
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(loss, (d, u), create_graph=True)


def test_empty_batch():
    k, b, d, u = (t.cuda() for t in case(batch=0))
    d.requires_grad_()
    u.requires_grad_()
    rot, trans, vel, acc, status = chronopath_se3_jets(
        3, k, b, d, u, return_status=True
    )
    assert rot.shape == (0, 5, 3, 3) and trans.shape == (0, 5, 3)
    assert vel.shape == acc.shape == (0, 5, 6) and status.item() == 0
    gd, gu = torch.autograd.grad(rot.sum(), (d, u))
    assert gd.shape == d.shape and gu.shape == u.shape


def test_ffi_validation():
    assert not hasattr(_core, "_cuda_launch")
    k, b, d, u = (t.cuda() for t in case())
    config = [2, 8, 5, 3, 3, 6, 1, 0, 1]
    status = torch.zeros(1, device=d.device, dtype=torch.int32)
    tensors = (
        k,
        b,
        d,
        u,
        d.new_empty((2, 8, 7)),
        d.new_empty((2, 7, 6)),
        d.new_empty((2, 5, 34)),
    )
    undersized = d.clone()
    undersized.untyped_storage().resize_(8)
    for launch, extra in [
        (_core._cuda_launch_forward_tensors, ()),
        (
            _core._cuda_launch_backward_tensors,
            (torch.zeros_like(d), torch.empty_like(d), torch.empty_like(u)),
        ),
    ]:
        buffers = (*tensors, *extra, status)
        for i, bad in (
            (0, k.cpu()),
            (1, b.T),
            (2, d.float()),
            (2, undersized),
            (5, d.flatten()[:84]),
            (3, u[:1]),
            (4, 0),
            (len(buffers) - 1, status.float()),
        ):
            with pytest.raises(ValueError):
                launch(
                    d.device.index, config, (*buffers[:i], bad, *buffers[i + 1 :]), ""
                )


def test_opcheck():
    k, b, d, u = (t.cuda() for t in case())
    args = k, b.unsqueeze(0), d.requires_grad_(), u.requires_grad_(), 3, 3
    torch.library.opcheck(torch.ops.lieflow.jets.default, args)
    torch.library.opcheck(
        torch.ops.lieflow.vjp.default,
        (*args[:2], d.detach(), u.detach(), 3, 3, d.new_ones((2, 5, 34))),
    )


@pytest.mark.parametrize("width", [3, 6])
@pytest.mark.parametrize("mode", ["func", "dual"])
@pytest.mark.parametrize("op", ["jets", "left_jets"])
def test_direct_jets_rejects_forward_ad(width, mode, op):
    k, b, d, u = (t.cuda() for t in case(width))

    def jets(x, y):
        return getattr(torch.ops.lieflow, op).default(k, b.unsqueeze(0), x, y, 3, 3)[0]

    if mode == "func":
        with pytest.raises(NotImplementedError, match="Forward-mode"):
            torch.func.jvp(jets, (d, u), (torch.ones_like(d), torch.ones_like(u)))
    else:
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(u, torch.ones_like(u))
            with pytest.raises(NotImplementedError, match="Forward-mode"):
                jets(d, dual)


@pytest.mark.parametrize("frame", ["body", "world", "spatial"])
def test_split_cuda(frame):
    def fn(p, k, b, d, u, order):
        return split_se3_eval_jets(p, k, b, d, u, order, frame=frame)

    data = case(p=4)
    e = errors(run(data, 4, fn=fn), run(data, 4, device="cpu", fn=fn))
    print("split parity", frame, e.tolist())
    assert e.max() < 1e-12
    k, b, d, u = (x.cuda() for x in case(batch=1, n=5, m=2))
    for jerk, quat in itertools.product((False, True), repeat=2):

        def evaluate(dx, t):
            return chronopath_split_se3_jets(
                3, k, b, dx, t, frame=frame, return_jerk=jerk, return_quat=quat
            )

        assert torch.autograd.gradcheck(
            evaluate, (d.requires_grad_(), u.requires_grad_()), fast_mode=True
        )
    compiled = torch.compile(fn, fullgraph=True)
    e = errors(run(data, 4, fn=compiled), run(data, 4, fn=fn))
    print("split fullgraph", frame, e.tolist())
    assert e.max() <= 1e-12


def test_split_graph():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _, step, d, u = training(F64, split=True)
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        with torch.no_grad():
            d.mul_(0.9)
            u.add_(0.01)
        graph.replay()
        e = errors(actual, step())
        print("split graph", e.tolist())
        assert e.max() <= 1e-12


def test_r3_op():
    k, _, d, u = (x.cuda() for x in case())
    x = d[..., :3].contiguous().requires_grad_()
    u.requires_grad_()
    op = torch.ops.lieflow.r3_jets.default
    torch.library.opcheck(op, (k, x, u, 3, 3))
    with pytest.raises(NotImplementedError):
        torch.func.jvp(lambda z: op(k, z, u, 3, 3)[0], (x,), (torch.ones_like(x),))
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(op(k, x, u, 3, 3)[0].sum(), x, create_graph=True)


@pytest.mark.parametrize("dtype", [F32, torch.bfloat16])
def test_split_low_precision(dtype):
    data = case(dtype=dtype)
    args = tuple(x.cuda() for x in data)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        got = split_se3_eval_jets(3, *args, frame="world")
    expected = split_se3_eval_jets(3, *(x.double() for x in data), frame="world")
    tol = 0.025 if dtype == torch.bfloat16 else 3e-6
    for x, y in zip(got, expected):
        torch.testing.assert_close(x.cpu().double(), y, atol=tol, rtol=tol)


def test_split_empty_status_and_side():
    for batch in (0, 2):
        args = tuple(t.cuda() for t in case(batch=batch, per_knots=False))
        out = split_se3_eval_jets(3, *args, return_status=True, side="left")
        assert out[1].shape == (batch, 5, 3) and out[-1].item() == 0
        if batch:
            right = split_se3_eval_jets(3, *args)
            for x, y in zip(out[:-1], right):
                torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)


def test_split_chronopath_compile_and_knot_sides():
    k = torch.tensor([0.0] * 3 + [0.5] * 3 + [1.0] * 3, device="cuda", dtype=F64)
    _, b, d, _ = (t.cuda() for t in case(p=2, n=6, batch=1))
    u = torch.tensor([0.5], device="cuda", dtype=F64)
    for side, idx in (("left", 2), ("right", 3)):
        out = split_se3_eval_jets(2, k, b, d[0], u, side=side)
        torch.testing.assert_close(out.trans[0], b[idx, 4:] + d[0, idx, :3])

    def evaluate(x, t):
        return chronopath_split_se3_jets(
            2, k, b, x, t, frame="world", return_quat=True, return_jerk=True
        )

    result = torch.compile(evaluate, fullgraph=True)(d[0], u)
    expected = evaluate(d[0], u)
    assert type(result) is type(expected)
    e = errors(result, expected)
    print("split chrono fullgraph", e.tolist())
    assert e.max() == 0.0


def test_split_overflow():
    k = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=F64, device="cuda")
    b = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 1e308, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1e308, 0.0, 0.0]],
        dtype=F64,
        device="cuda",
    )
    d = torch.zeros((2, 6), dtype=F64, device="cuda")
    d[1, 5] = 2.5
    u = torch.tensor([0.125], dtype=F64, device="cuda")
    for fn in (eval_se3_jets, split_se3_eval_jets):

        def evaluate(t):
            return fn(1, k, b, d, t, 1, frame="spatial", return_status=True)

        out = torch.compile(evaluate, fullgraph=True)(u)
        assert out[-1].item() & 4
        assert not out[2].isfinite().all()
        assert fn(1, k, b, d, u, 1, frame="body", return_status=True)[-1].item() == 0


def test_r3_accumulation_status():
    from lieflow.torch import _NVRTC

    k = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda", dtype=F64)
    x = k.new_zeros(1, 2, 3)
    u = k.new_zeros(1, 2)
    bar = k.new_zeros(1, 2, 4, 3)
    bar[:, :, 0, 0] = torch.finfo(F64).max
    gx, gu = torch.zeros_like(x), torch.zeros_like(u)
    status = torch.zeros(1, device="cuda", dtype=torch.int32)
    _core._cuda_r3_tensors(
        x.device.index,
        [1, 2, 2, 1, 0, 0, 0, 0, 1],
        (k, x, u, bar, gx, gu, status),
        True,
        _NVRTC,
    )
    assert gu.isfinite().all() and gx[0, 0, 0].isinf()
    assert status.item() == 4


def test_empty_r3_validation():
    from lieflow.torch import _launch_r3

    k = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda", dtype=F64)
    x = k.new_empty(0, 2, 3)
    u = k.new_empty(0, 2)
    for invalid in (k.cpu(), k.float(), k.repeat(1, 2)[:, ::2]):
        with pytest.raises(ValueError):
            _launch_r3(invalid, x, u, 1, 1)
    with pytest.raises(ValueError):
        _launch_r3(k, x, u, 1, 1, k.new_empty(0, 2, 3, 4))


def test_spatial_status_graph_replay():
    k = torch.tensor([0.0, 0.0, 1.0, 1.0], device="cuda", dtype=F64)
    b = k.new_tensor([[1.0, 0.0, 0.0, 0.0, 1e308, 0.0, 0.0]]).expand(2, -1).contiguous()
    d = k.new_zeros(2, 6)
    u = k.new_tensor([0.125])

    def evaluate():
        return split_se3_eval_jets(
            1, k, b, d, u, 1, frame="spatial", return_status=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = evaluate()
        for angle, expected in ((2.5, 4), (0.0, 0)):
            d[1, 5] = angle
            graph.replay()
            assert captured[-1].item() == expected
            torch.testing.assert_close(
                captured, evaluate(), rtol=0.0, atol=0.0, equal_nan=True
            )


@pytest.mark.parametrize("fn", [split_se3_eval_jets, chronopath_split_se3_jets])
def test_split_body_combine_overflow(fn):
    k = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=F64, device="cuda")
    b = k.new_tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1e308, 0.0, 0.0]]
    )
    d = k.new_zeros(2, 6)
    d[1, 5] = 2.5
    kwargs = {"max_order": 2} if fn is split_se3_eval_jets else {}
    out = fn(1, k, b, d, k[:1], frame="body", return_status=True, **kwargs)
    assert torch.isneginf(out[3][0, 1])
    assert out[-1].item() & 4


@pytest.mark.parametrize("frame", ["body", "world"])
@pytest.mark.parametrize(
    "fn",
    [
        eval_se3_jets,
        split_se3_eval_jets,
        chronopath_se3_jets,
        chronopath_split_se3_jets,
    ],
)
def test_pose_narrowing_overflow(fn, frame):
    k = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=F32, device="cuda")
    b = k.new_tensor([[1.0, 0.0, 0.0, 0.0, 3.402e38, 0.0, 0.0]]).repeat(2, 1)
    d = torch.zeros((2, 6), device="cuda", dtype=torch.bfloat16)
    u = d.new_zeros(1)
    chrono = fn in (chronopath_se3_jets, chronopath_split_se3_jets)
    kwargs = {"return_quat": True} if chrono else {"max_order": 1}
    out = fn(1, k, b, d, u, frame=frame, return_status=True, **kwargs)
    assert out[1].dtype == torch.bfloat16 and torch.isposinf(out[1][0, 0])
    if chrono:
        assert torch.isposinf(out[-2][0, 4])
    assert out[-1].item() & 4
