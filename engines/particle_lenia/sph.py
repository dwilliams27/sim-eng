"""SPH operators for particle perception.

Follows NPA paper Table 2. Currently O(N^2) pairwise — sufficient for
N <= ~5k on M2 Pro. Spatial hashing needed for larger systems.
"""

import jax.numpy as jnp

from .kernels import poly6_2d, spiky_grad_2d


def pairwise_displacements(pos, alive, epsilon, world_size):
    """Compute pairwise displacements with minimum-image periodic boundaries.

    Returns:
        r_vec: (N, N, D) displacement vectors (j -> i convention: pos[j] - pos[i])
        r_sq: (N, N) squared distances
        mask: (N, N) True for valid pairs (both alive, not self, within epsilon)
    """
    N = pos.shape[0]
    r_vec = pos[None, :, :] - pos[:, None, :]  # (N, N, D)
    # Minimum image convention
    r_vec = r_vec - world_size * jnp.round(r_vec / world_size)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)  # (N, N)

    mask = (
        alive[:, None] & alive[None, :]   # both alive
        & ~jnp.eye(N, dtype=bool)         # not self
        & (r_sq < epsilon ** 2)           # within support radius
    )
    return r_vec, r_sq, mask


def compute_density(pos, mass, alive, epsilon, world_size):
    """SPH density: rho_i = sum_j m_j W(r_ji)."""
    _, r_sq, mask = pairwise_displacements(pos, alive, epsilon, world_size)
    W = poly6_2d(r_sq, epsilon)
    W = jnp.where(mask, W, 0.0)
    return jnp.sum(mass[None, :] * W, axis=1)  # (N,)


def compute_density_gradient(pos, mass, alive, epsilon, world_size):
    """SPH density gradient: grad_rho_i = sum_j m_j W_grad(r_ji)."""
    r_vec, r_sq, mask = pairwise_displacements(pos, alive, epsilon, world_size)
    r_norm = jnp.sqrt(r_sq + 1e-12)
    W_grad = spiky_grad_2d(r_vec, r_norm, epsilon)  # (N, N, D)
    W_grad = jnp.where(mask[:, :, None], W_grad, 0.0)
    return jnp.sum(mass[None, :, None] * W_grad, axis=1)  # (N, D)
