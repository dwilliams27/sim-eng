"""SPH operators using precomputed neighbor lists.

All operators take a (N, K) neighbor index array from spatial.find_neighbors.
Invalid neighbors are marked with -1.
"""

import jax.numpy as jnp

from .kernels import poly6_2d, spiky_grad_2d


def compute_density(pos, mass, neighbors, epsilon, world_size):
    """SPH density: rho_i = sum_{j in N(i)} m_j W(r_ji)."""
    safe = jnp.maximum(neighbors, 0)            # (N, K)

    r_vec = pos[safe] - pos[:, None, :]          # (N, K, D)
    r_vec = r_vec - world_size * jnp.round(r_vec / world_size)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)          # (N, K)

    W = poly6_2d(r_sq, epsilon)
    W = jnp.where(neighbors >= 0, W, 0.0)

    return jnp.sum(mass[safe] * W, axis=1)       # (N,)


def compute_density_gradient(pos, mass, neighbors, epsilon, world_size):
    """SPH density gradient: grad_rho_i = sum_{j in N(i)} m_j W_grad(r_ji)."""
    safe = jnp.maximum(neighbors, 0)

    r_vec = pos[safe] - pos[:, None, :]
    r_vec = r_vec - world_size * jnp.round(r_vec / world_size)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)
    r_norm = jnp.sqrt(r_sq + 1e-12)

    W_grad = spiky_grad_2d(r_vec, r_norm, epsilon)     # (N, K, D)
    valid = (neighbors >= 0)
    W_grad = jnp.where(valid[:, :, None], W_grad, 0.0)

    return jnp.sum(mass[safe][:, :, None] * W_grad, axis=1)  # (N, D)
