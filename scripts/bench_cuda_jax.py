from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import lieflow.jax as lf


def measure(fn, args, repeats=10):
    compiled = jax.jit(fn).lower(*args).compile()
    for _ in range(5):
        jax.block_until_ready(compiled(*args))
    samples = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(repeats):
            result = compiled(*args)
        jax.block_until_ready(result)
        samples.append((perf_counter() - start) * 1e3 / repeats)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(result)))
    return median(samples)


def main():
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("JAX CUDA required")
    print(device.device_kind, jax.__version__, jax.config.jax_enable_x64, flush=True)
    k = jnp.r_[jnp.zeros(3), jnp.linspace(0, 1, 14), jnp.ones(3)]
    u = jnp.linspace(0.01, 0.99, 64)
    b = jnp.zeros((16, 7)).at[:, 0].set(1)

    def forward(d, b, k, u):
        return lf.chronopath_se3_jets(3, k, b, d, u, frame="world")

    def loss(*xs):
        y = forward(*xs)
        return jnp.mean(y.xi_s**2) + jnp.mean(y.xi_ss**2)

    for batch in (64, 256, 512, 1024, 2048):
        d = jnp.asarray(np.random.default_rng(4090).normal(0, 0.05, (batch, 16, 6)))
        args = (d, b, k, u)
        print(
            batch,
            measure(forward, args),
            measure(jax.value_and_grad(loss), args),
            flush=True,
        )


if __name__ == "__main__":
    main()
