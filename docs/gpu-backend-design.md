# GPU Backend Design (`lieflow`)

This document specifies the architecture, numerical contracts, and verification gates for an optional GPU/accelerator backend for `lieflow` batched spline evaluation and analytic differentiation. Measured CPU baselines on Apple Silicon are kept explicitly separate from unmeasured GPU design hypotheses and target budgets that must be validated once kernels are implemented.

## 1. Measured CPU Baselines & Target Crossover Hypotheses

### Measured Apple M1 Pro CPU Baselines (Single Spline, $N = 64$)

Measured on Apple M1 Pro (10-core: 8P + 2E, `arm64`, Rust `1.90.0` release, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `criterion 0.8.2`, `N = 64` control poses, `uniform_open` knots):

| Workload (`ord = 2`) | Single Sample | Serial $M=64$ | Serial $M=256$ | Rayon $M=256$ | Rayon $M=1024$ | Rayon $M=4096$ | Peak Measured CPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SO3` $p=3$ forward | 262.6 ns | 20.3 µs | 73.2 µs | 62.9 µs | 90.3 µs | 195.8 µs | 20.92 M/s (47.8 ns/elem) |
| `SE3` $p=3$ forward | 409.1 ns | 27.5 µs | 103.9 µs | 74.6 µs | 129.6 µs | 294.6 µs | 13.90 M/s (71.9 ns/elem) |
| `SO3` $p=5$ forward | 444.1 ns | 33.8 µs | 122.0 µs | 80.0 µs | 131.8 µs | 353.5 µs | 11.59 M/s (86.3 ns/elem) |
| `SE3` $p=5$ forward | 644.6 ns | 45.4 µs | 170.7 µs | 96.0 µs | 179.9 µs | 468.7 µs | 8.74 M/s (114.4 ns/elem) |
| `SO3` $p=3$ VJP | 596.2 ns | 40.2 µs | 152.0 µs | 120.6 µs | 213.0 µs | 524.7 µs | 7.81 M/s (128.1 ns/elem) |
| `SE3` $p=3$ VJP | 1.65 µs | 108.2 µs | 445.7 µs | 209.4 µs | 363.9 µs | 1.166 ms | 3.51 M/s (284.8 ns/elem) |
| `SE3` $p=5$ VJP | 2.71 µs | 180.8 µs | 721.9 µs | 1.857 ms | 4.518 ms | 10.212 ms | 0.40 M/s (2493 ns/elem) |

### Design Hypotheses: Extrapolated Crossover Regimes ($B$ Trajectories $\times$ $M$ Queries)

> **Note:** GPU numbers and crossover thresholds below are **unmeasured design hypotheses and performance targets**, extrapolated from single-spline M1 Pro Rayon throughput assuming linear scaling across $B$ trajectories. Actual GPU break-even points must be measured during Phase G1–G3 bring-up.

| Workload Regime | Typical Shape $(B, M)$ | Total Queries $B \times M$ | Extrapolated CPU Rayon Time (`SE3` $p=3$, `ord=2`) | Target Backend Hypothesis |
|---|---|---:|---:|---|
| Single-trajectory MPC / `chronopath` | $(1, 16\text{–}256)$ | $16\text{–}256$ | ~7–75 µs fwd / ~27–209 µs VJP ($M=16$ extrapolated; $M=64\text{..}4096$ measured) | **CPU (`lieflow-core`)** — GPU launch + transfer overhead exceeds CPU time |
| Small-batch planning / trajectory scoring | $(16\text{–}32, 32\text{–}64)$ | $512\text{–}2{,}048$ | ~80–180 µs fwd / ~260–650 µs VJP | **Expected crossover band** — target GPU break-even around $B \times M \gtrsim 1{,}024$ (VJP) / $2{,}048\text{–}4{,}096$ (fwd) for device-resident tensors |
| RL / Diffusion Policy / VLA decoding | $(64\text{–}1024, 32\text{–}128)$ | $2{,}048\text{–}131{,}072$ | ~0.2–9.4 ms fwd / ~0.7–37 ms VJP (+ H2D/D2H) | **GPU (CUDA / Metal)** — eliminates host-device sync; target $> 10\times$ step speedup to be validated |
| Large-scale offline rollout / imitation batch | $(1024\text{–}4096, 64\text{–}256)$ | $65{,}536\text{–}1{,}048{,}576$ | ~4.7–75 ms fwd / ~18.7–300 ms VJP (+ H2D/D2H) | **GPU (CUDA)** — target sub-millisecond to low-millisecond fused kernels |

Key measured observations driving this architecture:

1. **Host-device round-trips block GPU policy loops:** Today, `lieflow.torch` (`.cpu().numpy()`) and `lieflow.jax` (`jax.pure_callback(..., vmap_method="sequential")`) force synchronous device-to-host copies and break CUDA Graphs and XLA fusion. Keeping splines device-resident removes both PCIe transfers and Python/GIL dispatch stalls.
2. **Rayon scaling, atomic serial VJP, and heterogeneous-core jitter:** Below `PARALLEL_BATCH_THRESHOLD = 256`, batch calls stay serial. At $M = 4096$, `SE3 p=3` Rayon reaches `5.4×` forward (`13.90 M/s`) and `11.7×` VJP (`3.51 M/s`) over serial; note that the serial workspace VJP (`vjp_jets_batch_with_workspace_into`) uses a two-pass atomic staging path for $M > 256$ (`BATCH_STACK_LIMIT = 256`), whereas Rayon accumulates into thread-local buffers. Heavier quintic `SE3 p=5` batches (`eval ord=3`: `4.41 ms`, `VJP ord=2`: `10.21 ms` at $M=4096$) also show elevated Rayon tail latency on heterogeneous Apple Silicon P+E cores.

## 2. Core Purity & Ecosystem Crate Boundary

Following `rtgeomdl` and `chronopath` conventions:

- **`lieflow-core` and `lieflow-wasm` stay 100% Pure Rust CPU:** `#![forbid(unsafe_code)]`, MSRV `1.86`, zero CUDA, Metal, OpenCL, or `wgpu` dependencies. Every reference mathematical formula, Taylor polynomial, and error contract remains authoritative in `lieflow-core`.
- **Isolated accelerator bridge:** GPU kernels and FFI glue live in an optional sibling crate (`crates/lieflow-gpu`) or native C/CUDA/Metal modules loaded dynamically by `python/lieflow/torch.py` and `python/lieflow/jax.py`. `scripts/check_source.py` continues enforcing purity and zero-unsafe guarantees across `lieflow-core`, `lieflow-py`, and `lieflow-wasm` (while upstream `rtgeomdl-basis` independently enforces `#![forbid(unsafe_code)]`).
- **Backend dispatch policy:**
  - CPU tensors $\to$ `lieflow-core` (Rayon).
  - CUDA tensors (`f32` or `f64`) $\to$ CUDA driver/NVRTC kernels on caller's `CUstream`.
  - MPS tensors (`f32`) $\to$ Metal compute shaders; MPS `f64` is unsupported by Apple GPU hardware and must raise a clear `TypeError` or route explicitly to CPU (never silently downcasting `f64` to `f32`).

## 3. CUDA Backend Without `nvcc` / `cudart` Link Lock-In

PyTorch (`cu132`) and JAX (`cu129`) ship incompatible CUDA runtime wheels. Linking `libcudart` or requiring `nvcc` at wheel build time breaks coexistence. Instead:

1. **Independent runtime Driver & NVRTC loading:** Dynamically resolve `libcuda.so.1` and `libnvrtc.so` separately via `dlopen(..., RTLD_LAZY | RTLD_NOLOAD)` **first** so `lieflow` binds to the libraries already resident in the host process:
   - `libcuda.so.1` fallback on `RTLD_NOLOAD` miss: standard system loader `dlopen("libcuda.so.1", RTLD_LAZY)`.
   - `libnvrtc.so` fallback on `RTLD_NOLOAD` miss: active Python environment `nvidia/cuda_nvrtc/lib/libnvrtc.so.12` (or `.so.13`), then `LIEFLOW_NVRTC_PATH` / `CUDA_HOME/lib64`, then system loader default (`libnvrtc.so`).
2. **NVRTC compilation targets, caching & prewarming:** Ship self-contained CUDA C++17 kernel sources (`extern "C" __global__`, zero external CUDA headers). Compile via `nvrtcCompileProgram`:
   - Pass `--gpu-architecture=sm_XY` (queried via `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR`) to emit native **CUBIN** (`nvrtcGetCUBIN`) when NVRTC supports the target SM architecture; fall back to `--gpu-architecture=compute_XY` to emit **PTX** (`nvrtcGetPTX`) for driver-JIT loading via `cuModuleLoadData`.
   - Cache compiled artifacts in memory plus `$XDG_CACHE_HOME/lieflow/cuda_cache/` keyed by `(target_arch, artifact_kind, dtype, group, degree, max_order, kernel_sha256)`.
   - **Graph-capture prewarm:** NVRTC compilation and `cuModuleLoadData` allocate and synchronize inside the CUDA driver and **must be prewarmed** (during eager warmup or explicit `prewarm()`) before entering `torch.cuda.CUDAGraph` capture.
3. **Caller-stream execution:** Launch every kernel through `cuLaunchKernel` on the caller's `CUstream` (never `cuCtxSynchronize`, never creating private contexts, never touching the legacy default stream `0`).

## 4. Apple Silicon Metal / MPS Backend

On macOS (`arm64`), unified memory avoids H2D/D2H copies; our **design hypothesis** is that Metal becomes competitive around $B \times M \gtrsim 1{,}024$ (VJP) and $B \times M \gtrsim 2{,}048$ (forward jets), to be verified empirically once shaders are benchmarked:

- **PyTorch MPS path:** Embed `.metal` kernel source mirroring the CUDA kernel math and dispatch via `torch.mps.compile_shader` (PyTorch 2.6+), executing on the active MPS command buffer with zero Objective-C build dependencies in `maturin`.
- **Precision contract:** Apple Silicon GPUs execute compute shaders in IEEE-754 `float` (FP32) without native FP64 ALUs, so Metal supports `torch.float32` tensors only and is verified against `lieflow-core` FP64 reference replay on identical inputs.

## 5. PyTorch Zero-Host-Sync & CUDA Graph Safety

All PyTorch GPU/MPS ops must compose cleanly with `torch.cuda.CUDAGraph` and `torch.compile(fullgraph=True)`:

- **`torch.library.custom_op` registration:** Register `lieflow::se3_jets_fwd`, `lieflow::se3_jets_vjp`, `lieflow::se3_jets_jvp` (and `so3_*` counterparts) with `register_fake` metadata kernels and `register_autograd` hooks. Keep `python/lieflow/torch.py` dispatching CPU tensors directly to `lieflow._core` and GPU/MPS tensors to the custom ops.
- **Strict zero-host-sync contract:** Never call `.item()`, `.tolist()`, `.cpu()`, `torch.cuda.synchronize()`, or host-side error checks inside `forward`, `backward`, or `jvp`. Validate shapes/dtypes using tensor metadata only and pass `tensor.data_ptr()` + `torch.cuda.current_stream().cuda_stream` directly to the launcher.
- **Static tensor layouts:** Accept batched contiguous tensors `knots[K]` or `[B, K]`, `base_ctrl[B, N, 7]`, `delta_ctrl[B, N, 6]`, `params[B, M]` with static shapes; prohibit Python scalar ring indices or data-dependent control flow.
- **Graph-safe masking & 32-bit status diagnostics:** Preserve `torch.where` NaN-safe masking (consistent with `lieflow.torch.mask_where`). Avoid multi-kernel `torch.isfinite(...).all()` host-readback scans inside captured graphs; instead, write coarse error-category flags via `atomicOr` into an optional pre-allocated, naturally aligned 32-bit `uint32_t` device status word (zeroed on-stream at the start of every eager call or graph replay) that callers inspect outside the captured region.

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

1. **Stage 1 — Control Retraction & Relative Twists `(b, j)`:** Grid `(ceil(N / 128), B)` computes and stores BOTH retracted control poses $T_{b,j} = T^{\text{base}}_{b,j} \exp(\delta_{b,j})$ (`[B, N, 7]` for `SE3`, `[B, N, 4]` for `SO3`) AND adjacent relative twists $\Omega_{b,j} = \log(T_{b,j-1}^{-1} T_{b,j})$ (`[B, N-1, D]`, $D \in \{3, 6\}$). For $M \gg N$, Stage 1 cost is amortized across all $M$ queries.
2. **Stage 2 — Forward Jet Kernel `(b, m)`:** One thread per query `(b, m)` locates knot span $s$ via binary search (or $O(1)$ division when knots are uniform), evaluates cumulative basis derivatives $\tilde{B}_j^{(r)}(u)$ for $r \le \text{max\_order} \le 3$ in registers, loads the retracted anchor pose $T_{s-p}$ plus the **$p$ active relative twists** $\Omega_{s-p+1}, \dots, \Omega_s$, and executes the exact telescoping cumulative loop.
   - **Register estimate (`SE3`, $p \le 5$):** The anchor pose (`7` scalars) plus $p$ active twists ($p \times 6 \le 30$ scalars: `120 B` FP32 / `240 B` FP64) and forward cumulative basis table ($( \text{max\_order} + 1 )(p + 1) \le 24$ scalars: `96 B` FP32 / `192 B` FP64) fit within per-thread registers for $p \in \{3, 5\}$ without dynamic shared-memory allocation.
3. **Stage 3 — Backward VJP & Right-Jacobian Pullback:**
   - **Query adjoint sweep `(b, m)`:** Moving-time ($u$) differentiation of an order-$k$ jet requires cumulative basis derivatives up to order **`max_order + 1 <= 4`** (specifically, order-3 jerk $\bar{u}$ requires 4th derivatives $\tilde{B}_j^{(4)}(u)$, matching `se3_diff.rs` `cum_order = max_order + 1`; register table up to $5(p + 1) \le 30$ scalars for $p \le 5$, or constrained to $\text{max\_order} \le 2$ if a specialized `chronopath` kernel only computes $r \le 3$). Each thread replays the $p$ forward factors, accumulates $\bar{u}_{b,m}$, and produces $p + 1$ active retracted-pose cotangents $\bar{\eta}_{s-p..=s}$.
   - **Contention-reduced accumulation:** Because adjacent threads $m, m + 1$ along a trajectory typically share knot span $s$, each warp performs a **segmented warp-shuffle reduction** (`__shfl_down_sync` / Metal `simd_shuffle_down`) across contiguous threads with equal `(b, s)` before issuing at most one `atomicAdd` per warp-span boundary into `bar_eta[b, s - p + k]`.
   - **Tangent-retraction pullback `(b, j)`:** Because Stage 1 retracts $T_{b,j} = T^{\text{base}}_{b,j} \exp(\delta_{b,j})$, a final lightweight pass over `(b, j)` applies the right-Jacobian pullback $\bar{\delta}_{b,j} = J_r(\delta_{b,j})^\top \bar{\eta}_{b,j}$ (identity when $\delta_{b,j} = 0$, required for exact autograd whenever $\delta_{b,j} \ne 0$).

### Dual Precision (`f32` / `f64`) & Taylor Calibration

| Numerical Parameter | `f64` (CPU reference & CUDA target) | `f32` (CUDA & Metal target) | Calibration Basis |
|---|---|---|---|
| `SMALL_ANGLE_THRESHOLD` | `1.6` rad (degree 11/14 Horner) | `0.25` rad (degree 4/5 Horner) | Matches `f32::EPSILON` (`1.19e-7`) to $< 1$ ULP with minimal FMA depth |
| Near-$\pi$ $J_l^{-1}$ coefficient | $\frac{1}{\theta^2} - \frac{1}{2\theta}\cot(\frac{\theta}{2})$ | $\frac{1}{\theta^2} - \frac{1}{2\theta}\cot(\frac{\theta}{2})$ | Eliminates removable $0/0$ cancellation near $\theta = \pi$ |
| `JACOBIAN_SINGULARITY_TOL` | $\min\!\bigl(10^{-6}, \max(10^{-12}, 16\,\varepsilon_{64}\,\frac{\theta}{2})\bigr)$ | $\min\!\bigl(10^{-4}, \max(10^{-5}, 16\,\varepsilon_{32}\,\frac{\theta}{2})\bigr)$ | Matches `lie/taylor.rs` `MAX_SINGULARITY_TOL` cap while guarding $2\pi k$ poles |
| Target parity vs CPU `f64` | $\le 10^{-12}$ (jets), $\le 10^{-11}$ (VJP) | $\le 5 \times 10^{-5}$ (jets), $\le 2 \times 10^{-4}$ (ord-2 VJP) | Target acceptance gates for Phase G1–G3 parity harness |

### Batched Tensor ABI & 32-Bit Device Status Contract

| Tensor | `SO3` Shape | `SE3` Shape | Dtype | Notes |
|---|---|---|---|---|
| `knots` | `[K]` or `[B, K]` | `[K]` or `[B, K]` | `f32` / `f64` | $K = N + p + 1$; broadcast `[K]` when `knots_batched = 0` |
| `base_ctrl` | `[B, N, 4]` | `[B, N, 7]` | `f32` / `f64` | Unit quaternion `[w, x, y, z]` (+ translation `[tx, ty, tz]`) |
| `delta_ctrl` | `[B, N, 3]` | `[B, N, 6]` | `f32` / `f64` | Right-trivialized control perturbations (`requires_grad`) |
| `params` | `[B, M]` | `[B, M]` | `f32` / `f64` | Query parameters $u \in [t_p, t_N]$ |
| `rot` / `trans` | `[B, M, 3, 3]` / — | `[B, M, 3, 3]` / `[B, M, 3]` | `f32` / `f64` | Forward pose matrices and translations |
| `vel`, `acc`, `jerk` | `[B, M, 3]` each | `[B, M, 6]` each | `f32` / `f64` | Right-trivialized body-frame geometric derivatives |
| `bar_ctrl` / `bar_u` | `[B, N, 3]` / `[B, M]` | `[B, N, 6]` / `[B, M]` | `f32` / `f64` | Reverse-mode cotangents after $J_r(\delta)^\top$ pullback |
| `status` (optional) | `[1]` | `[1]` | `uint32` (`int32` view) | Aligned 32-bit `atomicOr` coarse flags (`0x01` non-finite, `0x02` out-of-domain, `0x04` $2\pi k$ pole or non-finite/overflow detection) |

`status` is zeroed on-stream before every eager launch or CUDA Graph replay (`cuMemsetD32Async` / `status.zero_()`). It intentionally reports only coarse error categories without host sync; callers needing exact per-sample `LieError` details (offending angle, span, or index) replay the flagged batch on `lieflow-core` CPU outside the graph region.

### Memory Footprint & Traffic Estimate (Design Budget)

For a representative RL/VLA batch ($B = 1024, N = 64, M = 64, p = 3, \text{ord} = 2$) in `SE3` `f32` (`4 B`/scalar):

- **Inputs (`3.50 MiB`):** `base_ctrl` (`1.75 MiB`) + `delta_ctrl` (`1.50 MiB`) + `params` (`0.25 MiB`) + broadcast `knots` (`272 B`).
- **Stage 1 intermediates (`3.23 MiB`):** retracted poses `T[1024, 64, 7]` (`1.75 MiB`) + relative twists `Omega[1024, 63, 6]` (`1.48 MiB`) — target working set expected to fit inside modern desktop GPU L2 caches (e.g., 50–72 MiB) / Apple Silicon SLC, to be verified via hardware counters.
- **Forward outputs (`6.00 MiB`):** `rot` (`2.25 MiB`) + `trans` (`0.75 MiB`) + `vel` (`1.50 MiB`) + `acc` (`1.50 MiB`).
- **Per-query traffic estimate (`SE3` `p=3, ord=2`, `f32`):** Each thread reads `~128 B` (`params` `4 B` + anchor `T_{s-3}` `28 B` + `p = 3` twists `72 B` + active knots `24 B`, heavily reused across neighboring queries in the same span) and writes `96 B` (`rot` `36 B` + `trans` `12 B` + `vel` `24 B` + `acc` `24 B`) for an estimated `~600` FLOPs (forward) / `~2{,}400` FLOPs (VJP), making compute-bound behavior a primary design hypothesis to profile with Nsight Compute.

## 8. Mandatory Verification Gates Before Shipping GPU

No GPU backend implementation may merge without passing every gate on real hardware:

1. **0-skip real-device gate:** CUDA and MPS pytest jobs parse JUnit XML and fail if `skipped > 0`.
2. **CUPTI `SOLVE_SPAN` audit:** Profiling a steady-state forward + VJP + optimizer step on CUDA must record `H2D = 0`, `D2H = 0`, and `sync = 0` inside the profiled span.
3. **StableHLO IR zero-callback gate:** Lowering `jax.jit(jax.vmap(jax.value_and_grad(loss)))` asserts `"callback" not in ir` and `"pure_callback" not in ir`.
4. **CUDA Graph capture & replay parity:** Prewarm module compilation, capture forward + backward (including on-stream `status.zero_()`) in `torch.cuda.CUDAGraph`, mutate input buffers in place across replays, and verify numerical parity against eager CUDA and CPU `f64` `lieflow-core`.
5. **Process isolation:** PyTorch (`cu132`) and JAX (`cu129`) GPU tests run in separate OS processes to verify runtime `libcuda`/`libnvrtc` coexistence without allocator or context interference.

## 9. Phased Delivery Plan & Target Entrypoints

1. **Phase G1 — Kernel Core & CUDA NVRTC Driver:** Implement independent `libcuda`/`libnvrtc` loader, `sm_XY` CUBIN / `compute_XY` PTX cache, Stage 1–3 `SO3`/`SE3` kernels (`f32` + `f64`) with $J_r(\delta)^\top$ pullback, and CPU `f64` reference parity + benchmark crossover validation.
2. **Phase G2 — PyTorch Custom Ops & Metal/MPS:** Register `torch.library.custom_op` (CUDA + `torch.mps.compile_shader`), verify `torch.compile(fullgraph=True)`, CUDA Graph capture/replay, and CUPTI `SOLVE_SPAN` audit.
3. **Phase G3 — JAX XLA FFI v1:** Register native `XLA_FFI_Api` handlers and `jax.extend.core.Primitive` rules (`vmap`, `jvp`, `transpose`), verifying StableHLO zero-callback IR and `JAX_ENABLE_X64={0,1}` parity.

| Symbol / Op | PyTorch Custom Op | JAX XLA FFI Target | Backends |
|---|---|---|---|
| Forward jets (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_fwd` | `lieflow_{so3,se3}_jets_fwd_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| Reverse VJP (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_vjp` | `lieflow_{so3,se3}_jets_vjp_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| Forward JVP (`SO3` / `SE3`) | `lieflow::{so3,se3}_jets_jvp` | `lieflow_{so3,se3}_jets_jvp_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
| `chronopath` fused `ord=2` | `lieflow::chronopath_se3_jets` | `lieflow_chronopath_se3_jets_ffi` | CUDA (`f32`/`f64`), MPS (`f32`) |
