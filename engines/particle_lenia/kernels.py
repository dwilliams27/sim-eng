"""SPH kernels from the NPA paper (Kim et al. 2026, arXiv:2601.16096).

Poly6 for scalar weights, Spiky for gradient estimation.
Equations (1) and (10), 2D normalization constants.
"""

import jax.numpy as jnp


def poly6_2d(r_sq: jnp.ndarray, epsilon: float) -> jnp.ndarray:
    """Poly6 kernel: W_e(r) = (4 / pi * e^8) * (e^2 - r^2)^3 for r^2 <= e^2.

    Takes squared distances directly (avoids sqrt).
    """
    eps_sq = epsilon ** 2
    norm = 4.0 / (jnp.pi * epsilon ** 8)
    return norm * jnp.maximum(eps_sq - r_sq, 0.0) ** 3


def spiky_grad_2d(
    r_vec: jnp.ndarray,
    r_norm: jnp.ndarray,
    epsilon: float,
) -> jnp.ndarray:
    """Spiky gradient kernel: W_e^grad(r) = (10 / pi * e^5) * (e - ||r||)^2 * r_hat.

    Returns zero vector when r_norm == 0 or r_norm >= epsilon.

    Args:
        r_vec: displacement vectors, shape (..., D)
        r_norm: scalar distances, shape (...)
        epsilon: support radius
    """
    norm = 10.0 / (jnp.pi * epsilon ** 5)
    safe_r = jnp.maximum(r_norm, 1e-10)
    magnitude = norm * jnp.maximum(epsilon - r_norm, 0.0) ** 2
    r_hat = r_vec / safe_r[..., None]
    return magnitude[..., None] * r_hat
