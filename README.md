# lieflow

Pure-Rust Lie group cumulative B-splines and analytic differentiation on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$, with zero-allocation CPU hot paths, Python/NumPy/PyTorch/JAX bindings, and WebAssembly support.

## Ecosystem Position

`lieflow` sits between B-spline geometry and time-optimal robotics trajectory generation:

```text
rtgeomdl  ──►  lieflow  ──►  chronopath
(B-spline      (SO(3)/SE(3)   (time-optimal path
 basis &        cumulative     parameterization &
 knots)         jets & AD)     control)
```

- **`rtgeomdl`** supplies exact B-spline basis evaluation, knot vectors, and CSR sparse matrix primitives via the published crates.io dependency [`rtgeomdl-basis`](https://crates.io/crates/rtgeomdl-basis) (`0.5.5`, zero default runtime dependencies).
- **`lieflow`** lifts cumulative B-splines onto $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$, providing arbitrary-degree position/velocity/acceleration/jerk jets, forward-mode JVP, reverse-mode VJP, and sparse CSR control-pose Jacobians.
- **`chronopath`** consumes geometric $\mathrm{SE}(3)$ jets $(R(s), p(s), \xi_s, \xi_{ss})$ via `lieflow.torch.chronopath_se3_jets` and `lieflow.jax.chronopath_se3_jets` for differentiable trajectory optimization and control.

## Mathematical Foundation

- **Lie group conventions (Solà, Deray & Atchuthan, 2018):** Right-trivialized body-frame tangent velocities $\xi = (v, \omega) \in \mathbb{R}^6$, exact `exp`/`log`, left and right Jacobians ($J_l$, $J_r$) and their inverses, `rplus`/`rminus`, `lplus`/`lminus`, adjoint maps, and Lie brackets.
- **Cumulative B-splines (Sommer et al., CVPR 2020):** On knot span $i$ with degree $p$, control poses $T_{i-p}, \dots, T_i$, and relative twists $\Omega_j = \log(T_{i-p+j-1}^{-1} T_{i-p+j})$:
  $$T(u) = T_{i-p} \prod_{j=1}^{p} \exp\!\bigl(\tilde{B}_j(u)\,\Omega_j\bigr)$$
- **Exact telescoping cumulative derivatives:** Cumulative basis derivatives $\tilde{B}_j^{(r)}(u)$ ($r \le 4$) are computed analytically via lower-degree B-spline basis derivatives without finite differences, propagating exact body-frame velocity, acceleration, and jerk jets alongside moving-time ($u$) and control-pose tangent derivatives.
- **Singularity-safe numerics:**
  - Small-angle regimes ($\theta < 1.6\text{ rad}$) use degree-11/14 Horner Taylor expansions with full IEEE-754 `f64` precision.
  - Near $\theta = \pi$, $J_l^{-1}$ uses the half-angle form $\frac{1}{\theta^2} - \frac{1}{2\theta}\cot(\frac{\theta}{2})$ rather than $\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta}$, eliminating removable $0/0$ cancellation at $\theta = \pi$ while explicitly guarding true $2\pi k$ Jacobian singularities (`LieError::JacobianSingularity`).

## Workspace Crate Map

| Crate / Path | Role | Dependencies / Constraints |
|---|---|---|
| [`crates/lieflow-core`](crates/lieflow-core) | Pure-Rust CPU core (`SO3`, `SE3`, splines, `diff`, `parallel`, `linalg`) | `#![forbid(unsafe_code)]`, MSRV 1.86, zero-alloc workspace APIs, upstream `rtgeomdl-basis 0.5.5` (crates.io) |
| [`crates/lieflow-py`](crates/lieflow-py) + [`python/lieflow`](python/lieflow) | PyO3/maturin extension (`lieflow._core`) + NumPy, PyTorch, JAX autograd | `pyo3`, `numpy`, upstream `rtgeomdl-basis 0.5.5`, optional `torch` / `jax` |
| [`crates/lieflow-wasm`](crates/lieflow-wasm) | Pure-CPU WebAssembly bindings (`wasm32-unknown-unknown`) | `#![forbid(unsafe_code)]`, no `rayon`/`faer` |

## Quick Start

### Rust

```rust
use lieflow_core::{SE3JetCotangent, SE3Spline, Side, SE3, SO3};

let poses: Vec<SE3> = (0..16)
    .map(|i| {
        let t = i as f64 * 0.15;
        let rot = SO3::exp(&[0.2 * t.sin(), -0.15 * t.cos(), 0.1 * t]).unwrap();
        SE3::from_rot_trans(rot, [t, 0.3 * t.sin(), 0.0]).unwrap()
    })
    .collect();

let spline = SE3Spline::uniform_open(3, poses, 0.1, 0.0).unwrap();
let (u_min, u_max) = spline.domain();
let u = 0.5 * (u_min + u_max);

let mut ws = spline.workspace().unwrap();
let jet = spline.eval_jet_with_workspace(u, 2, Side::Right, &mut ws).unwrap();
let _spatial_vel = jet.spatial_vel();

let us = [u_min + 0.1, u, u_max - 0.1];
let cots = [SE3JetCotangent {
    pose: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    vel: [0.0; 6],
    acc: [0.0; 6],
    jerk: [0.0; 6],
}; 3];
let mut bar_ctrl = vec![[0.0; 6]; spline.num_control_poses()];
let mut bar_u = [0.0; 3];
spline.vjp_jets_batch_into(&us, 2, &cots, &mut bar_ctrl, &mut bar_u).unwrap();

let jac_csr = spline.jet_jacobian_csr(&us, 2).unwrap();
assert_eq!(jac_csr.ncols, 6 * spline.num_control_poses());
```

### Python (NumPy, PyTorch, JAX)

```python
import numpy as np
import lieflow

N = 16
t = np.linspace(0.0, 1.5, N)
xi = np.stack([t, 0.3 * np.sin(t), np.zeros(N), 0.2 * np.sin(t), -0.15 * np.cos(t), 0.1 * t], axis=-1)
ctrl = lieflow.se3_exp(xi)

spline = lieflow.SE3Spline.uniform_open(degree=3, control_poses=ctrl, dt=0.1, t0=0.0)
u_min, u_max = spline.domain
u = np.linspace(u_min + 0.05, u_max - 0.05, 64)
qt, rot, trans, vel, acc, jerk = spline.eval_jets(u, max_order=2)
data, indices, indptr, nrows, ncols = spline.jet_jacobian_csr(u, order=2)
```

### Batch fitting and differentiable controls

All three spline classes expose `fit_lsq_batch(poses, params, knots, degree, init_ctrl=None, weights=None, ...)`. Samples have shape `[B,M,4]` for SO3 or `[B,M,7]` for SE3 and SplitSE3. With no initial controls, `pin_start=1` and `pin_end=1` independently pin the first and last sample rows in input order. The same rule applies to `fit_lsq`. Pinning more than one control at either boundary requires explicit initial controls (`[B,N,D]` for batches). Weights may be shared `[M]` or independent `[B,M]`. The result contains contiguous float64 controls, one read-only knot vector and per-fit convergence, iteration, cost and gradient arrays. Rust takes flattened chunks in batch order with the same shared parameters. Enable `diff,linalg` for fitting and `parallel` for Rayon.

```python
from lieflow import SE3Spline
from lieflow.torch import se3_rplus, chronopath_se3_jets

fit = SE3Spline.fit_lsq_batch(samples, params, knots, 3, init_ctrl=initial, pin_start=1)
controls = se3_rplus(reference, xi)
jets = chronopath_se3_jets(3, device_knots, controls, s_query=query)
loss = jets.trans.square().mean() + jets.xi_s.square().mean()
loss.backward()
```

Torch and JAX provide `so3_exp`, `so3_rplus`, `se3_exp`, `se3_rplus`, `split_se3_rplus` and `rot6d_to_quat`. Tangents use translation followed by rotation. Split translation increments are world vectors. Rotation 6D inputs represent two independent matrix columns. Zero or collinear columns have no unique rotation. Quaternion outputs are scalar first and their sign can change across matrix conversion branches. Jet calls accept an optional tangent and differentiate through ambient controls. Use JAX `vmap` for independent SE3 splines.

With `maturin develop --release --features cuda`, keep all inputs on the same CUDA device. BF16 group inputs promote to FP32. CUDA exponential, retraction, logarithm and right-difference kernels support first-order reverse mode only. Warm up before CUDA Graph capture. For GPU verification run `PYTHONSAFEPATH=1 TRITON_DEFAULT_FP_FUSION=1 pytest tests/python/test_cuda_torch.py tests/python/test_cuda_g4.py tests/python/test_cuda_g6.py` on a CUDA host. Run `cargo bench -p lieflow-core --all-features --bench core_suite -- fit_lsq` to measure the online and 256-chunk workloads.

### Flow matching on poses

NumPy, Torch and JAX expose `so3_log(q)`, `se3_log(pose)`, `so3_rminus(target, base)`, `se3_rminus(target, base)` and `split_se3_rminus(target, base)`. Leading dimensions broadcast for differences. Supply nonzero scalar-first quaternions with four coordinates or poses with seven coordinates. Outputs have three or six coordinates. The principal rotation has length at most π. At exactly π the quaternion vector selects the axis and the logarithm is discontinuous across the cut.

```python
import lieflow.torch as lf

velocity = lf.se3_rminus(target, base)
interpolated = lf.se3_rplus(base, tau * velocity)
residual = lf.se3_rminus(prediction, interpolated)
loss = residual.square().sum(-1).mean()
```

Here `tau` is scalar or has a trailing singleton dimension. SE3 uses the body twist of the relative pose. For linear world-frame translation use `split_se3_rminus` and `split_se3_rplus` together. CPU Torch and JAX support forward and reverse differentiation. CUDA uses first-order reverse mode with ambient quaternion and translation gradients.

PyTorch differentiable `chronopath` jets (reverse-mode VJP & forward-mode JVP):

```python
import torch
from lieflow.torch import chronopath_se3_jets

knots = torch.tensor(spline.knots, dtype=torch.float64)
base_ctrl = torch.tensor(ctrl, dtype=torch.float64)
delta_ctrl = torch.zeros((N, 6), dtype=torch.float64, requires_grad=True)
params = torch.tensor(u, dtype=torch.float64, requires_grad=True)

rot, trans, xi_s, xi_ss = chronopath_se3_jets(3, knots, base_ctrl, delta_ctrl, params)
loss = (trans**2).sum() + (xi_s**2).sum() + (xi_ss**2).sum()
loss.backward()
```

JAX differentiable `chronopath` jets (`jit` / `grad` / `vmap`, `float32` & `float64`):

```python
import jax
import jax.numpy as jnp
from lieflow.jax import chronopath_se3_jets

def loss_fn(delta_ctrl, params):
    rot, trans, xi_s, xi_ss = chronopath_se3_jets(
        3, jnp.asarray(spline.knots), jnp.asarray(ctrl), delta_ctrl, params
    )
    return jnp.sum(trans**2) + jnp.sum(xi_s**2) + jnp.sum(xi_ss**2)

grad_delta, grad_u = jax.grad(loss_fn, argnums=(0, 1))(
    jnp.zeros((N, 6)), jnp.asarray(u)
)
```

### JAX CUDA via XLA FFI v1

On Linux, install a CUDA-enabled JAX and build with `maturin develop --release --features cuda`. The tested configuration uses JAX and jaxlib 0.12.1 with an NVIDIA RTX 4090. JAX needs its CUDA plugin and a compatible NVRTC shared library at runtime. Set `LIEFLOW_NVRTC` to the library path if automatic discovery fails. Neither Torch nor CUDA headers, nvcc or jaxlib headers are needed to build the extension.

The same JAX calls select the CPU implementation or CUDA at lowering time. For example, with device arrays including `delta_ctrl` of shape `[B,N,6]`, run

```python
import jax
import lieflow.jax as lf

@jax.jit
def evaluate(knots, controls, delta_ctrl, query):
    return lf.chronopath_se3_jets(
        3, knots, controls, delta_ctrl, s_query=query, frame="world"
    )

jets = evaluate(knots, controls, delta_ctrl, query)
```

Supply shared knots and queries or one row per batch. An unbatched path preserves the full query shape, including scalar queries. CUDA supports degrees 1–8 and orders 0–3. The handlers consume XLA device buffers on its active stream, with module compilation during initialization. BF16 kernel arguments promote to FP32 and results cast back. Device status failures produce NaNs in affected lanes while preserving the existing named tuples. Knots are treated as fixed for the CUDA pullback. Use first-order reverse mode for FFI operations. Forward-mode JVP is unsupported. Atomic gradient accumulation can vary in the last bits between runs.

#### RTX 4090 steady-state measurements

Run `JAX_ENABLE_X64=0 python scripts/bench_cuda_jax.py` and repeat with `JAX_ENABLE_X64=1`. Each entry is milliseconds per batch, measured as the median of five blocks of ten calls after five warmups, with synchronization at block boundaries. The workload evaluates world-frame cubic SE(3) jets through acceleration with 16 controls and 64 shared queries. The gradient step differentiates the sum of mean squared velocity and acceleration with respect to control increments. The GPU was shared, so these timings include contention.

| Paths | FP32 forward | FP32 value and grad | FP64 forward | FP64 value and grad |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.136 | 0.244 | 0.354 | 0.961 |
| 256 | 0.191 | 0.244 | 0.350 | 0.579 |
| 512 | 0.241 | 0.352 | 0.358 | 1.024 |
| 1024 | 0.247 | 0.579 | 0.465 | 1.792 |
| 2048 | 0.356 | 0.693 | 0.918 | 3.404 |

### Split translation and rotation

`SplitSE3Spline` uses the same scalar-first pose rows as `SE3Spline` (`qw, qx, qy, qz, px, py, pz`). The rotation follows the cumulative SO(3) spline. Translation follows a Euclidean B-spline with the same knots. A control perturbation adds its first three components directly to the position and applies its last three as a right rotation increment. The split pose Jacobian uses this same convention.

```python
knots = lieflow.uniform_clamped_knots(3, len(ctrl), t0=0.0, t1=1.5)
split = lieflow.SplitSE3Spline(3, knots, ctrl)
sample = split.eval_jets([0.25, 0.75], frame="world")
vertical_speed = sample.vel[:, 2]
```

The default `body` frame uses body twists. The `world` frame gives Cartesian velocity and world angular velocity. The `spatial` frame gives the spatial twist, whose linear part is Cartesian velocity minus the cross product of world angular velocity and position. Acceleration and jerk differentiate the chosen velocity. All evaluators keep their original tuple lengths and zero-fill unused derivative slots.

PyTorch and JAX expose `se3_eval_jets`, `split_se3_eval_jets`, `chronopath_se3_jets` and `chronopath_split_se3_jets`. These default to `side="right"`. Use `side="left"` to take left limits at interior knots. ChronoPath results expose `rot`, `trans`, `xi_s`, `xi_ss`, and optionally `xi_sss` and `pose_quat`. Positional unpacking still works. JAX distinguishes named tuples from plain tuples in pytrees. For a pullback obtained from `values, pullback = jax.vjp(fn, ...)`, pass `pullback(type(values)(*cotangents))`.

## Benchmarks (Apple M1 Pro, `criterion 0.8.2`)

Measured on Apple M1 Pro (10-core: 8P + 2E, `arm64`), Rust `1.90.0`, release profile (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`), `cargo bench -p lieflow-core --bench core_suite -- --warm-up-time 1 --measurement-time 2 --sample-size 30` (64 control poses, `uniform_open` knots).

### Lie Group Primitives (`f64`, median latency)

| Operation | `SO3` small (`0.05`) | `SO3` general (`1.2`) | `SO3` near-$\pi$ (`3.1`) | `SE3` small (`0.05`) | `SE3` general (`1.2`) | `SE3` near-$\pi$ (`3.1`) |
|---|---:|---:|---:|---:|---:|---:|
| `exp` | 19.5 ns | 19.1 ns | 19.4 ns | 46.3 ns | 47.3 ns | 53.6 ns |
| `log` | 8.3 ns | 10.2 ns | 9.0 ns | 49.1 ns | 51.4 ns | 65.6 ns |
| `left_jacobian` | 26.6 ns | 26.8 ns | 28.9 ns | 103.2 ns | 103.2 ns | 110.3 ns |
| `left_jacobian_inv` | 30.6 ns | 30.8 ns | 29.5 ns | 117.1 ns | 117.1 ns | 118.0 ns |

### Single-Sample Spline & Analytic Diff (Zero-Alloc Reused Workspace, Median)

| Workload (`N = 64`) | `SO3` $p=3$ | `SO3` $p=5$ | `SE3` $p=3$ | `SE3` $p=5$ |
|---|---:|---:|---:|---:|
| `eval_with_workspace` | 157.2 ns | 272.6 ns | 277.4 ns | 471.2 ns |
| `eval_jet_with_workspace` (`ord = 0 / 1 / 2 / 3`) | 182 / 213 / 263 / 340 ns | 308 / 362 / 444 / 586 ns | 275 / 367 / 409 / 555 ns | 465 / 560 / 645 / 776 ns |
| `jvp_jet_with_workspace` (`ord = 2`) | 562.1 ns | 904.0 ns | 1.62 µs | 2.59 µs |
| `vjp_jet_active_with_workspace_into` (`ord = 2`) | 596.2 ns | 943.9 ns | 1.65 µs | 2.71 µs |
| `pose_jacobian_active_with_workspace_into` | 551.1 ns | 837.0 ns | 1.86 µs | 3.02 µs |
| `jet_jacobians_active_with_workspace_into` (`ord = 2`) | 817.1 ns | 1.32 µs | 2.96 µs | 4.77 µs |

### Batch Throughput & Sparse CSR Assembly (`ord = 2`, Median)

| Workload | $M = 64$ | $M = 256$ | $M = 1024$ | $M = 4096$ | Peak Throughput |
|---|---:|---:|---:|---:|---:|
| `SO3` $p=3$ eval serial / Rayon | 20.3 / 20.8 µs | 73.2 / 62.9 µs | 285.8 / 90.3 µs | 1.104 ms / 195.8 µs | **20.92 M/s** (5.6×) |
| `SE3` $p=3$ eval serial / Rayon | 27.5 / 28.9 µs | 103.9 / 74.6 µs | 411.2 / 129.6 µs | 1.601 ms / 294.6 µs | **13.90 M/s** (5.4×) |
| `SO3` $p=5$ eval serial / Rayon | 33.8 / 35.3 µs | 122.0 / 80.0 µs | 459.8 / 131.8 µs | 1.800 ms / 353.5 µs | **11.59 M/s** (5.1×) |
| `SE3` $p=5$ eval serial / Rayon | 45.4 / 46.8 µs | 170.7 / 96.0 µs | 692.0 / 179.9 µs | 2.658 ms / 468.7 µs | **8.74 M/s** (5.7×) |
| `SO3` $p=3$ VJP serial / Rayon | 40.2 / 40.2 µs | 152.0 / 120.6 µs | 1.192 ms / 213.0 µs | 4.740 ms / 524.7 µs | **7.81 M/s** (9.0×) |
| `SE3` $p=3$ VJP serial / Rayon | 108.2 / 109.6 µs | 445.7 / 209.4 µs | 3.419 ms / 363.9 µs | 13.619 ms / 1.166 ms | **3.51 M/s** (11.7×) |
| `SO3` $p=3$ CSR (`pose` / `jet ord=2`) | — | 212.7 / 243.3 µs | 629.6 / 941.2 µs | — | 1.63 / 1.09 M/s |
| `SE3` $p=3$ CSR (`pose` / `jet ord=2`) | — | 580.3 / 964.0 µs | 2.278 / 3.415 ms | — | 0.45 / 0.30 M/s |

> **Notes:** At $M = 64$ (below `PARALLEL_BATCH_THRESHOLD = 256`), the Rayon batch entrypoints take the serial bypass without spawning worker tasks. For serial workspace VJP (`vjp_jets_batch_with_workspace_into`) at $M > 256$ (`BATCH_STACK_LIMIT = 256`), `lieflow-core` executes a two-pass atomic staging path to preserve zero-mutation error semantics without heap allocation, whereas Rayon accumulates into thread-local buffers.

See [`docs/gpu-backend-design.md`](docs/gpu-backend-design.md) for the benchmark-grounded GPU/MPS backend roadmap (CUDA NVRTC, Metal/MPS, CUDA Graph-safe PyTorch ops, and JAX XLA FFI v1).

## Verification Guarantees

- **Zero unsafe code:** `#![forbid(unsafe_code)]` enforced across every crate entrypoint by `scripts/check_source.py`.
- **Zero-allocation hot paths:** Verified by a custom counting global allocator (`crates/lieflow-core/tests/alloc_count.rs`) across Lie primitives, spline evaluation, and analytic differentiation.
- **Analytic derivative accuracy:** Central $O(h^2)$ finite-difference checks across clamped, open, and non-uniform knots, plus JVP/VJP adjoint inner-product symmetry and `torch.autograd.gradcheck` / JAX finite-difference checks.
- **Portability & supply chain:** CI enforces Rust 1.86 MSRV, `wasm32-unknown-unknown` builds, strict internal module layering (`scripts/check_layers.py`), `cargo deny check`, and zero-skip isolated NumPy/PyTorch/JAX test suites.

## License

Licensed under the [MIT License](LICENSE).
