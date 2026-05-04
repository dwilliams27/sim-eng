"""Particle and world state definitions."""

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


def init_world(
    config: SimConfig,
    n_initial: int,
    rng_key: jax.random.PRNGKey,
) -> WorldState:
    """Create initial world with n_initial alive particles.

    Total alive mass is 1.0 (each particle gets 1/n_initial).
    """
    N = config.max_particles
    C = config.n_channels
    D = config.dim

    k1, k2 = jax.random.split(rng_key)

    pos = jax.random.uniform(k1, (N, D)) * config.world_size
    vel = jnp.zeros((N, D))
    state = jax.random.normal(k2, (N, C)) * 0.1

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

    return WorldState(
        particles=particles,
        mass_pool=jnp.array(0.0),
        next_id=jnp.array(N, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
    )
