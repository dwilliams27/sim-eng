"""Hand-designed force rule (v0).

Replaced by neural MLP in phase 2. This rule gives particles a
density-matching force: they move toward regions where local density
matches their genome-encoded preferred density.
"""

import jax.numpy as jnp

from .sph import compute_density, compute_density_gradient


def compute_forces(particles, config, neighbors):
    """Density-matching force based on genome channel 0.

    Each particle's genome[0] encodes a preferred local density.
    Force pushes particles down the density gradient when overcrowded,
    up the gradient when too sparse.

    Args:
        neighbors: (N, K) int32 from spatial.find_neighbors

    Returns: (N, D) force vectors.
    """
    pos = particles.pos
    mass = particles.mass
    alive = particles.alive
    eps = config.epsilon
    ws = config.world_size

    density = compute_density(pos, mass, neighbors, eps, ws)
    density_grad = compute_density_gradient(pos, mass, neighbors, eps, ws)

    # Genome channel 0 -> preferred density (shifted positive)
    preferred = jnp.abs(particles.state[:, 0]) + 0.1
    density_error = density - preferred

    # Normalize gradient direction
    grad_norm = jnp.linalg.norm(density_grad, axis=-1, keepdims=True)
    safe_grad = density_grad / jnp.maximum(grad_norm, 1e-8)

    force = -config.force_strength * density_error[:, None] * safe_grad

    return jnp.where(alive[:, None], force, 0.0)
