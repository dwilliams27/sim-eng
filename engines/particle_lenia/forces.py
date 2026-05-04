"""Hand-designed force rule (v0).

Replaced by neural MLP in phase 2. This rule gives particles a
density-matching force: they move toward regions where local density
matches their genome-encoded preferred density.

A genome-dependent interaction term modulates the force: particles with
similar genomes (kin) attract, while particles with different genomes
(strangers) repel.
"""

import jax.numpy as jnp

from .kernels import poly6_2d, spiky_grad_2d
from .sph import compute_density


def compute_forces(particles, config, neighbors):
    """Genome-modulated density-matching force.

    For each pair (i, j) the force combines density-matching with
    genome-dependent attraction/repulsion into a single pairwise
    interaction.  The genome affinity directly modulates the density
    error, so that kin tolerate (and are attracted to) higher local
    density, while strangers amplify repulsion.

    Both components share the same pairwise spiky-gradient kernel and
    mass weighting, ensuring Newton's 3rd law by construction (the
    pairwise scalar ``w_ij`` is symmetric).

    Args:
        neighbors: (N, K) int32 from spatial.find_neighbors

    Returns: (N, D) force vectors.
    """
    pos = particles.pos
    mass = particles.mass
    alive = particles.alive
    eps = config.epsilon
    ws = config.world_size
    G = config.n_genome_channels

    # --- Shared pairwise geometry ---
    safe = jnp.maximum(neighbors, 0)                         # (N, K)
    valid = neighbors >= 0                                    # (N, K)

    # Displacement vectors to neighbors (minimum-image periodic)
    r_vec = pos[safe] - pos[:, None, :]                       # (N, K, D)
    r_vec = r_vec - ws * jnp.round(r_vec / ws)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)                       # (N, K)
    r_norm = jnp.sqrt(r_sq + 1e-12)                           # (N, K)

    # Spiky gradient kernel (same as compute_density_gradient uses)
    W_grad = spiky_grad_2d(r_vec, r_norm, eps)                # (N, K, D)
    W_grad = jnp.where(valid[:, :, None], W_grad, 0.0)

    # --- Density-matching component ---
    density = compute_density(pos, mass, neighbors, eps, ws)

    # Genome channel 0 -> preferred density (shifted positive)
    preferred = jnp.abs(particles.state[:, 0]) + 0.1
    density_error = density - preferred                       # (N,)

    # Symmetrize: average the density errors of each (i, j) pair so both
    # particles feel the same scalar magnitude -> Newton's 3rd law.
    err_i = density_error[:, None]                            # (N, 1)
    err_j = density_error[safe]                               # (N, K)
    avg_err = 0.5 * (err_i + err_j)                           # (N, K)
    avg_err = jnp.where(valid, avg_err, 0.0)

    # --- Genome-dependent component ---
    genome = particles.state[:, :G]                           # (N, G)
    genome_i = genome[:, None, :]                             # (N, 1, G)
    genome_j = genome[safe]                                   # (N, K, G)

    # Genome L2 distance
    d_genome = jnp.sqrt(
        jnp.sum((genome_i - genome_j) ** 2, axis=-1) + 1e-12
    )                                                         # (N, K)

    # Affinity: positive for kin, negative for strangers
    affinity = 1.0 - d_genome / config.genome_affinity_radius # (N, K)
    affinity = jnp.where(valid, affinity, 0.0)

    # --- Combined pairwise force ---
    # The genome affinity modulates the density-matching force.
    #
    # The density error is remapped through err/(1 + err^2) which is
    # bounded in [-0.5, 0.5].  This prevents the density-matching
    # component from overwhelming the genome component while preserving
    # its sign.  The genome affinity is added directly, so:
    #
    #   w_ij = affinity_ij  -  avg_err / (1 + avg_err^2)
    #
    # Any pair with affinity > 0.5 will attract.  Strangers (affinity < 0)
    # always repel since both terms are negative.
    # At affinity == 0 (crossover): pure (damped) density-matching.
    w = affinity - avg_err / (1.0 + avg_err ** 2)            # (N, K)

    force = jnp.sum(
        config.force_strength * w[:, :, None]
        * mass[safe][:, :, None] * W_grad,
        axis=1,                                               # (N, D)
    )

    return jnp.where(alive[:, None], force, 0.0)
