"""Particle and world state definitions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from typing import NamedTuple

from .config import SimConfig


class ParticleState(NamedTuple):
    """Per-particle arrays. All shapes have leading dim N = max_particles."""
    pos: jnp.ndarray        # (N, D)
    vel: jnp.ndarray        # (N, D)
    state: jnp.ndarray      # (N, C) — first n_genome_channels are heritable genome
    mass: jnp.ndarray       # (N,)
    energy: jnp.ndarray     # (N,)
    alive: jnp.ndarray      # (N,) bool
    age: jnp.ndarray        # (N,) int32
    lineage_id: jnp.ndarray # (N,) int32 — unique per particle ever created
    parent_id: jnp.ndarray  # (N,) int32 — lineage_id of parent, -1 for founders


class WorldState(NamedTuple):
    """Full simulation state."""
    particles: ParticleState
    mass_pool: jnp.ndarray   # scalar — mass released by dead particles
    next_id: jnp.ndarray     # scalar int32 — next lineage id to assign
    step_count: jnp.ndarray  # scalar int32
    # Spatial resource patches (optional — None means uniform energy_income only)
    resource_centers: jnp.ndarray | None = None   # (R, D)
    resource_radii: jnp.ndarray | None = None     # (R,)
    resource_strengths: jnp.ndarray | None = None  # (R,)
    resource_levels: jnp.ndarray | None = None     # (R,) current patch levels, 0-1


def init_world(
    config: SimConfig,
    n_initial: int,
    rng_key: jax.random.PRNGKey,
    *,
    resource_centers: jnp.ndarray | None = None,
    resource_radii: jnp.ndarray | None = None,
    resource_strengths: jnp.ndarray | None = None,
    resource_levels: jnp.ndarray | None = None,
) -> WorldState:
    """Create initial world with n_initial alive particles.

    Total alive mass is 1.0 (each particle gets 1/n_initial).
    Genome channels initialized uniform [0,1] for color variety;
    phenotype channels initialized small normal.
    """
    N = config.max_particles
    C = config.n_channels
    D = config.dim
    G = config.n_genome_channels

    k1, k2, k3 = jax.random.split(rng_key, 3)

    pos = jax.random.uniform(k1, (N, D)) * config.world_size
    vel = jnp.zeros((N, D))

    # Genome: uniform [0,1] gives visible color diversity at init
    # Phenotype: small random for symmetry breaking
    genome = jax.random.uniform(k2, (N, G))
    phenotype = jax.random.normal(k3, (N, C - G)) * 0.1
    state = jnp.concatenate([genome, phenotype], axis=1)

    alive = jnp.arange(N) < n_initial

    if n_initial > 0:
        mass = jnp.where(alive, 1.0 / n_initial, 0.0)
        energy = jnp.where(alive, 1.0, 0.0)
    else:
        mass = jnp.zeros(N)
        energy = jnp.zeros(N)

    particles = ParticleState(
        pos=pos,
        vel=vel,
        state=state,
        mass=mass,
        energy=energy,
        alive=alive,
        age=jnp.zeros(N, dtype=jnp.int32),
        lineage_id=jnp.arange(N, dtype=jnp.int32),
        parent_id=jnp.full(N, -1, dtype=jnp.int32),
    )

    # Default resource_levels to ones when patches are provided
    if resource_centers is not None and resource_levels is None:
        resource_levels = jnp.ones(resource_centers.shape[0], dtype=jnp.float32)

    return WorldState(
        particles=particles,
        mass_pool=jnp.array(0.0),
        next_id=jnp.array(N, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
        resource_centers=resource_centers,
        resource_radii=resource_radii,
        resource_strengths=resource_strengths,
        resource_levels=resource_levels,
    )
