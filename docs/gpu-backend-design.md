# GPU Backend Design (`lieflow`)

This document specifies the architecture, numerical contracts, and verification gates for an optional GPU/accelerator backend for `lieflow` batched spline evaluation and analytic differentiation, grounded in measured CPU performance on Apple Silicon.

## 1. Benchmark-Grounded Motivation & Crossover Analysis

All CPU baselines below were measured on Apple M1 Pro (10-core: 8P + 2E, `arm64`, Rust `1.90.0` release, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `criterion 0.8.2`, `N = 64` control poses, `uniform_open` knots):

| Workload (`ord = 2`) | Single Sample | Serial $M=64$ | Serial $M=256$ | Rayon $M=256$ | Rayon $M=1024$ | Rayon $M=4096$ | Peak CPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SO3` $p=3$ forward | 262.6 ns | 20.3 µs | 73.2 µs | 62.9 µs | 90.3 µs | 195.8 µs | 20.92 M/s (47.8 ns/elem) |
| `SE3` $p=3$ forward | 409.1 ns | 27.5 µs | 103.9 µs | 74.6 µs | 129.6 µs | 294.6 µs | 13.90 M/s (71.9 ns/elem) |
| `SO3` $p=5$ forward | 444.1 ns | 33.8 µs | 122.0 µs | 80.0 µs | 131.8 µs | 353.5 µs | 11.59 M/s (86.3 ns/elem) |
| `SE3` $p=5$ forward | 644.6 ns | 45.4 µs | 170.7 µs | 96.0 µs | 179.9 µs | 468.7 µs | 8.74 M/s (114.4 ns/elem) |
| `SO3` $p=3$ VJP | 596.2 ns | 40.2 µs | 152.0 µs | 120.6 µs | 213.0 µs | 524.7 µs | 7.81 M/s (128.1 ns/elem) |
| `SE3` $p=3$ VJP | 1.65 µs | 108.2 µs | 445.7 µs | 209.4 µs | 363.9 µs | 1.166 ms | 3.51 M/s (284.8 ns/elem) |
| `SE3` $p=5$ VJP | 2.71 µs | 180.8 µs | 721.9 µs | 1.857 ms | 4.518 ms | 10.212 ms | 0.40 M/s (2493 ns/elem) |

### Empirical Crossover Regimes ($B$ Trajectories $\times$ $M$ Queries)

| Workload Regime | Typical Shape $(B, M)$ | Total Queries $B \times M$ | CPU Rayon Wall Time (`SE3` $p=3$, `ord=2`) | Recommended Backend |
|---|---|---:|---:|---|
| Single-trajectory MPC / `chronopath` | $(1, 16\text{–}256)$ | $16\text{–}256$ | 7–75 µs fwd / 27–209 µs VJP | **CPU (`lieflow-core`)** — GPU launch + PCIe transfer exceeds runtime |
| Small-batch planning / trajectory scoring | $(16\text{–}32, 32\text{–}64)$ | $512\text{–}2{,}048$ | 80–180 µs fwd / 260–650 µs VJP | **Crossover band** — GPU wins for VJP ($B \times M \gtrsim 1{,}024$) and Metal/CUDA-Graph forward when tensors already live on device |
| RL / Diffusion Policy / VLA decoding | $(64\text{–}1024, 32\text{–}128)$ | $2{,}048\text{–}131{,}072$ | 0.2–9.4 ms fwd / 0.7–37 ms VJP (+ H2D/D2H) | **GPU (CUDA / Metal)** — eliminates host-device sync and delivers $10\text{–}50\times$ step speedup |
| Large-scale offline rollout / imitation batch | $(1024\text{–}4096, 64\text{–}256)$ | $65{,}536\text{–}1{,}048{,}576$ | 4.7–75 ms fwd / 18.7–300 ms VJP (+ H2D/D2H) | **GPU (CUDA)** — compute-bound, saturates SMs with `< 0.5–3 ms` fused kernels |

Key observations driving this design:

1. **Host-device transfer dominates before CPU compute does:** Today, `lieflow.torch` (`.cpu().numpy()`) and `lieflow.jax` (`jax.pure_callback(..., vmap_method="sequential")`) force synchronous device-to-host copies and break CUDA Graphs / XLA fusion. Keeping trajectories resident on GPU removes both PCIe traffic and Python/GIL dispatch stalls.
2. **Rayon saturation & heterogeneous-core tail latency:** Below `PARALLEL_BATCH_THRESHOLD = 256`, `lieflow-core` stays serial. At $M = 4096$, `SE3 p=3` scales `5.4×` forward and `11.7×` VJP over serial, saturating the 8 performance cores. Heavier quintic `SE3 p=5` paths (`eval ord=3`: `4.41 ms`, `VJP ord=2`: `10.21 ms` at $M=4096$) also experience E-core straggler jitter on heterogeneous Apple Silicon — a problem absent on uniform SIMT GPU grids.

## 2. Core Purity & Ecosystem Crate Boundary

Following `rtgeomdl` and `chronopath` conventions:

- **`lieflow-core` and `lieflow-wasm` stay 100% Pure Rust CPU:** `#![forbid(unsafe_code)]`, MSRV `1.86`, zero CUDA, Metal, OpenCL, or `wgpu` dependencies. Every reference mathematical formula, Taylor polynomial, and error contract stays authoritative in `lieflow-core`.
- **Isolated accelerator bridge:** GPU kernels and FFI glue live in an optional sibling crate (`crates/lieflow-gpu`) or native C/CUDA/Metal modules loaded dynamically by `python/lieflow/torch.py` and `python/lieflow/jax.py`. `scripts/check_source.py` continues enforcing purity and zero-unsafe guarantees across `lieflow-core`, `rtgeomdl-basis`, and `lieflow-wasm`.
- **Backend dispatch policy:**
  - CPU tensors $\to$ `lieflow-core` (Rayon).
  - CUDA tensors (`f32` or `f64`) $\to$ CUDA NVRTC driver kernels on caller's `CUstream`.
  - MPS tensors (`f32`) $\to$ Metal compute shaders; MPS `f64` is rejected by Metal hardware and routes explicitly to CPU or raises a clear `TypeError` (never silently downcasting `f64` to `f32`).

## 3. CUDA Backend Without `nvcc` / `cudart` Link Lock-In

PyTorch (`cu132`) and JAX (`cu129`) ship incompatible CUDA runtime wheels. Linking `libcudart` or requiring `nvcc` at wheel build time breaks coexistence. Instead:

1. **Runtime Driver + NVRTC resolution:** Dynamically load `libcuda.so.1` and `libnvrtc.so` using `dlopen(..., RTLD_LAZY | RTLD_NOLOAD)` **first** so `lieflow` binds directly to the driver and NVRTC libraries already loaded by PyTorch or JAX in the current process. Only if `RTLD_NOLOAD` returns `NULL`, fall back in order to:
   - Active Python environment `nvidia/cuda_nvrtc/lib/libnvrtc.so.12` (or `.so.13`),
   - `LIEFLOW_NVRTC_PATH` / `CUDA_HOME/lib64`,
   - System loader default (`libnvrtc.so`).
2. **Embedded kernel templates & cubin cache:** Ship self-contained CUDA C++17 kernel sources (no external CUDA headers required; declare `extern "C" __global__` entrypoints with explicit primitive math). Compile on first use via `nvrtcCompileProgram` targeting the active device's `compute_XY` (`CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR`) and cache compiled cubins in memory plus `$XDG_CACHE_HOME/lieflow/cubin/` keyed by `(sm_arch, dtype, group, degree, max_order, kernel_sha256)`.
3. **Caller-stream execution:** Launch every kernel through `cuLaunchKernel` on the caller's `CUstream` (never `cuCtxSynchronize`, never creating private contexts, never touching the legacy default stream `0`).

## 4. Apple Silicon Metal / MPS Backend

On macOS (`arm64`), unified memory removes H2D/D2H transfers, making Metal profitable starting at $B \times M \gtrsim 1{,}024$ for `SE3` VJP and $B \times M \gtrsim 2{,}048$ for forward jets:

- **PyTorch MPS path:** Embed `.metal` kernel source mirroring the CUDA kernel math and dispatch via `torch.mps.compile_shader` (PyTorch 2.6+), executing on the active MPS command buffer with zero Objective-C build dependencies in `maturin`.
- **Precision & verification:** Because Apple Silicon GPUs execute compute shaders in IEEE-754 `float` (FP32) without native FP64 ALUs, Metal supports `torch.float32` tensors only and is validated against `lieflow-core` FP64 reference replay on identical inputs.

## 5. PyTorch Zero-Host-Sync & CUDA Graph Safety

All PyTorch GPU/MPS ops must compose cleanly with `torch.cuda.CUDAGraph` and `torch.compile(fullgraph=True)`:

- **`torch.library.custom_op` registration:** Register `lieflow::se3_jets_fwd`, `lieflow::se3_jets_vjp`, `lieflow::se3_jets_jvp` (and `so3_*` counterparts) with `register_fake` metadata kernels and `register_autograd` hooks. Keep `python/lieflow/torch.py` dispatching CPU tensors directly to `lieflow._core` and GPU/MPS tensors to the custom ops.
- **Strict zero-host-sync contract:** Never call `.item()`, `.tolist()`, `.cpu()`, `torch.cuda.synchronize()`, or host-side error checks inside `forward`, `backward`, or `jvp`. Validate shapes/dtypes using tensor metadata only and pass `tensor.data_ptr()` + `torch.cuda.current_stream().cuda_stream` directly to the launcher.
- **Static tensor layouts:** Accept batched contiguous tensors `knots[B or 1, K]`, `base_ctrl[B, N, 7]`, `delta_ctrl[B, N, 6]`, `params[B, M]` with static shapes; prohibit Python scalar ring indices or data-dependent control flow.
- **Graph-safe masking & diagnostics:** Preserve `torch.where` NaN-safe masking (consistent with `lieflow.torch.mask_where`). Avoid multi-kernel `torch.isfinite(...).all()` host-readback checks inside captured graphs; instead, write non-finite or $2\pi k$ Jacobian singularity flags into an optional pre-allocated 1-byte device status tensor that callers inspect outside the graph capture region.

## 6. JAX XLA FFI v1 Zero-Callback Integration

Replace `jax.pure_callback(..., vmap_method="sequential")` in `python/lieflow/jax.py` with native XLA FFI v1 handlers:

- **FFI handler ABI:** Expose C-ABI symbols using `XLA_FFI_Api` (`XLA_FFI_Stream_Get` for the XLA CUDA stream, `XLA_FFI_DeviceOrdinal_Get` for device selection) and register them via `jax.ffi.register_ffi_target` for `"CUDA"` (keeping CPU FFI or `lieflow._core` for `"cpu"`).
- **Custom `jax.extend.core.Primitive` rules:** Implement `se3_jets_p` / `so3_jets_p` and their linear/adjoint primitives with:
  - `abstract_eval`: exact output shapes and dtype promotion respecting `JAX_ENABLE_X64=1` (`f64`) and `JAX_ENABLE_X64=0` (`f32`).
  - `batching` (`vmap`): folds arbitrary leading batch dimensions into flat batch size $B$ and launches a single 2D GPU grid `(M, B)` instead of sequentializing across trajectories.
  - `jvp` and `transpose`: invoke native JVP/VJP FFI targets directly without emitting any host callback.
- **Zero-callback IR invariant:** Every `jax.jit` + `jax.vmap` + `jax.grad` lowering emits `stablehlo.custom_call` exclusively and satisfies `"callback" not in lowered.as_text()`.

## 7. Kernel Layout, Dual Precision & Numerical Bounds

### Three-Stage Parallel Decomposition

1. **Stage 1 — Control Retraction & Relative Twists `(b, j)`:** Grid `(ceil(N / 128), B)` retracts $T_{b,j} = T^{\text{base}}_{b,j} \exp(\delta_{b,j})$ and computes $\Omega_{b,j} = \log(T_{b,j-1}^{-1} T_{b,j})$ into `[B, N-1, D]` ($D = 3$ for $\mathrm{SO}(3)$, $6$ for $\mathrm{SE}(3)$). For $M \gg N$, Stage 1 cost is amortized across all $M$ query points.
2. **Stage 2 — Forward Jet Kernel `(b, m)`:** One thread per query `(b, m)` locates knot span $i$ via binary search (or $O(1)$ division when knots are flagged uniform), computes cumulative basis derivatives $\tilde{B}_j^{(r)}(u)$ ($r \le 3$) in registers, loads the $p + 1$ active twists $\Omega_{i-p+1..i}$, and runs the exact telescoping cumulative loop.
   - **Register budget (`SE3`, $p \le 5$):** Active twists require $p \times 6 \le 30$ scalars (`120 B` in FP32, `240 B` in FP64); cumulative basis table requires $4(p + 1) \le 24$ scalars (`96 B` FP32, `192 B` FP64). Everything stays register-resident with zero dynamic shared-memory pressure for cubic ($p=3$) and quintic ($p=5$) splines.
3. **Stage 3 — Backward VJP Kernel `(b, m)`:** One thread per query replays the $p$ forward factors in registers and executes the reverse adjoint sweep, producing $p + 1$ active control cotangents $\bar{\delta}_{i-p..i}$ and scalar $\bar{u}_{b,m}$.
   - **Contention-free accumulation:** Because adjacent threads $m, m + 1$ along a trajectory share the same knot span $i$, each warp performs a **segmented warp-shuffle reduction** (`__shfl_down_sync` / Metal `simd_shuffle_down`) across contiguous threads with equal `(b, span)` before issuing at most one `atomicAdd` per warp-span boundary into `bar_ctrl[b, base + k]`. This reduces global atomic traffic by up to $32\times$ on dense query grids.

### Dual Precision (`f32` / `f64`) & Taylor Calibration

| Numerical Parameter | `f64` (CUDA + CPU reference) | `f32` (CUDA + Metal/MPS) | Calibration Basis |
|---|---|---|---|
| `SMALL_ANGLE_THRESHOLD` | `1.6` rad (degree 11/14 Horner) | `0.25` rad (degree 4/5 Horner) | Matches `f32::EPSILON` (`1.19e-7`) to $< 1$ ULP with minimal FMA depth |
| Near-$\pi$ $J_l^{-1}$ coefficient | $\frac{\theta}{2}\cot(\frac{\theta}{2})$ | $\frac{\theta}{2}\cot(\frac{\theta}{2})$ | Eliminates removable $0/0$ cancellation near $\theta = \pi$ |
| `JACOBIAN_SINGULARITY_TOL` | $\max(10^{-12}, 16\,\varepsilon_{64}\,\frac{\theta}{2})$ | $\max(10^{-5}, 16\,\varepsilon_{32}\,\frac{\theta}{2})$ | Guards true $\theta = 2\pi k$ poles above FP32 trig noise floor |
| Parity vs CPU `f64` reference | $\le 10^{-12}$ (jets), $\le 10^{-11}$ (VJP) | $\le 5 \times 10^{-5}$ (jets), $\le 2 \times 10^{-4}$ (ord-2 VJP) | Verified by deterministic FP64 replay on identical inputs |

### Batched Tensor ABI & Device Status Contract

All GPU kernels share a uniform C-contiguous batched tensor layout across PyTorch CUDA, PyTorch MPS, and JAX XLA FFI v1:

| Tensor | `SO3` Shape | `SE3` Shape | Dtype | Notes |
|---|---|---|---|---|
| `knots` | `[K]` or `[B, K]` | `[K]` or `[B, K]` | `f32` / `f64` | $K = N + p + 1$; broadcast `[K]` when `knots_batched = 0` |
| `base_ctrl` | `[B, N, 4]` | `[B, N, 7]` | `f32` / `f64` | Unit quaternion `[w, x, y, z]` (+ translation `[tx, ty, tz]`) |
| `delta_ctrl` | `[B, N, 3]` | `[B, N, 6]` | `f32` / `f64` | Right-trivialized control perturbations (`requires_grad`) |
| `params` | `[B, M]` | `[B, M]` | `f32` / `f64` | Query parameters $u \in [t_p, t_N]$ |
| `rot` / `trans` | `[B, M, 3, 3]` / — | `[B, M, 3, 3]` / `[B, M, 3]` | `f32` / `f64` | Forward pose matrices and translations |
| `vel`, `acc`, `jerk` | `[B, M, 3]` each | `[B, M, 6]` each | `f32` / `f64` | Right-trivialized body-frame geometric derivatives |
| `bar_ctrl` / `bar_u` | `[B, N, 3]` / `[B, M]` | `[B, N, 6]` / `[B, M]` | `f32` / `f64` | Reverse-mode cotangents accumulated via warp-segmented reduction |
| `status` (optional) | `[1]` | `[1]` | `uint8` | Bitmask: `0x01` non-finite, `0x02` out-of-domain, `0x04` $2\pi k$ singularity |

Keeping `status` as an atomic-OR device byte avoids synchronous host readbacks inside CUDA Graphs while still allowing eager callers or post-step watchdogs to surface exact `LieError` conditions.

### Kernel Parameterization & Memory Footprint

For a representative RL/VLA batch ($B = 1024, N = 64, M = 64, p = 3, \text{ord} = 2$) in `SE3` `f32`:

- **Inputs:** `base_ctrl` (`1.8 MiB`) + `delta_ctrl` (`1.5 MiB`) + `params` (`0.25 MiB`) + broadcast `knots` (`< 1 KiB`) $\approx$ **`3.6 MiB`**.
- **Stage 1 relative twists:** `[1024, 63, 6]` $\approx$ **`1.5 MiB`** — stays entirely in L2 cache on RTX 4090 (72 MiB L2) / H100 (50 MiB L2) / Apple M1 Pro (SLC).
- **Forward outputs (`ord = 2`):** `rot` (`2.25 MiB`) + `trans` (`0.75 MiB`) + `vel` (`1.5 MiB`) + `acc` (`1.5 MiB`) $\approx$ **`6.0 MiB`**.
- **Arithmetic intensity:** Each `SE3` `p=3, ord=2` query performs $\sim 600$ FLOPs (forward) and $\sim 2{,}400$ FLOPs (VJP) for only ~`96 B` of L2 traffic, placing `lieflow` solidly in the compute-bound regime once $B \times M \ge 4{,}096$.

## 8. Mandatory Verification Gates Before Shipping GPU

No GPU backend implementation may merge without passing every gate on real hardware:

1. **0-skip real-device gate:** CUDA and MPS pytest jobs parse JUnit XML and fail if `skipped > 0`.
2. **CUPTI `SOLVE_SPAN` audit:** Profiling a steady-state forward + VJP + optimizer step on CUDA must record `H2D = 0`, `D2H = 0`, and `sync = 0` inside the profiled span.
3. **StableHLO IR zero-callback gate:** Lowering `jax.jit(jax.vmap(jax.value_and_grad(loss)))` asserts `"callback" not in ir` and `"pure_callback" not in ir`.
4. **CUDA Graph capture & replay parity:** Capture forward + backward in `torch.cuda.CUDAGraph`, mutate input buffers in place across multiple replays, and verify numerical parity against eager CUDA and CPU `f64` `lieflow-core`.
5. **Process isolation:** PyTorch (`cu132`) and JAX (`cu129`) GPU tests run in separate OS processes to verify runtime `libcuda`/`libnvrtc` coexistence without allocator or context interference.

## 9. Phased Delivery Plan

1. **Phase G1 — Kernel Core & CUDA NVRTC Driver:** Implement dynamic `libcuda`/`libnvrtc` loader, cubin cache, Stage 1–3 `SO3`/`SE3` kernels (`f32` + `f64`), and FP64 CPU reference parity harness.
2. **Phase G2 — PyTorch Custom Ops & Metal/MPS:** Register `torch.library.custom_op` (CUDA + `torch.mps.compile_shader`), verify `torch.compile(fullgraph=True)`, CUDA Graph capture/replay, and CUPTI `SOLVE_SPAN` audit.
3. **Phase G3 — JAX XLA FFI v1:** Register native `XLA_FFI_Api` handlers and `jax.extend.core.Primitive` rules (`vmap`, `jvp`, `transpose`), verifying StableHLO zero-callback IR and `JAX_ENABLE_X64={0,1}` parity.

### Target Accelerator Entrypoints

| Symbol / Op | PyTorch Custom Op | JAX XLA FFI Target | Backends |
|---|---|---|---|
| Forward jets (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_fwd` | `lieflow_{so3,se3}_jets_fwd_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| Reverse VJP (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_vjp` | `lieflow_{so3,se3}_jets_vjp_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| Forward JVP (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_jvp` | `lieflow_{so3,se3}_jets_jvp_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| `chronopath` fused `ord=2` | `lieflow::chronopath_se3_jets` | `lieflow_chronopath_se3_jets_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
