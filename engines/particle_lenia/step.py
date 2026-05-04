"""Full simulation step: spatial hashing -> forces -> integration -> lifecycle.

The physics substep (neighbor finding, SPH, forces, integration) is
JIT-compiled for performance. Lifecycle (death, fission) stays in
Python due to dynamic shapes.
"""

import functools

import jax
import jax.numpy as jnp

from .state import WorldState
from .spatial import find_neighbors
from .forces import compute_forces
from .replication import apply_death, attempt_fission

_VEL_DAMPING = 0.98


@functools.partial(jax.jit, static_argnums=(1,))
def _physics(particles, config):
    """JIT-compiled: spatial hashing + SPH forces + Euler integration."""
    neighbors = find_neighbors(
        particles.pos, particles.alive, config.epsilon, config.world_size)

    forces = compute_forces(particles, config, neighbors)

    new_vel = particles.vel * _VEL_DAMPING + config.dt * forces
    new_pos = (particles.pos + config.dt * new_vel) % config.world_size

    new_vel = jnp.where(particles.alive[:, None], new_vel, 0.0)
    new_pos = jnp.where(particles.alive[:, None], new_pos, particles.pos)

    return particles._replace(pos=new_pos, vel=new_vel)


def step(world: WorldState, config, rng_key) -> WorldState:
    """Advance the simulation by one timestep.

    Mass invariant: sum(mass * alive) + mass_pool = constant.
    """
    # --- Physics (JIT'd) ---
    particles = _physics(world.particles, config)

    # --- Energy ---
    if world.resource_centers is not None:
        resource_income = _resource_energy(
            particles.pos, particles.alive,
            world.resource_centers, world.resource_radii,
            world.resource_strengths, config.world_size,
        )
    else:
        resource_income = 0.0

    new_energy = (
        world.particles.energy      # energy from before physics
        + config.energy_income       # base trickle
        + resource_income            # spatial resource bonus
        - config.metabolic_cost_per_mass * world.particles.mass
    )
    new_energy = jnp.where(particles.alive, new_energy, 0.0)

    new_age = particles.age + particles.alive.astype(jnp.int32)

    particles = particles._replace(energy=new_energy, age=new_age)

    # --- Lifecycle (not JIT'd — dynamic shapes in fission) ---
    rng_key, k1, k2 = jax.random.split(rng_key, 3)
    particles, released_mass = apply_death(particles, config)
    particles, new_next_id = attempt_fission(particles, config, k2, world.next_id)

    return world._replace(
        particles=particles,
        mass_pool=world.mass_pool + released_mass,
        next_id=new_next_id,
        step_count=world.step_count + 1,
    )


def _resource_energy(pos, alive, centers, radii, strengths, world_size):
    """Per-particle energy income from spatial resource patches."""
    diff = pos[:, None, :] - centers[None, :, :]
    diff = diff - world_size * jnp.round(diff / world_size)
    dist = jnp.linalg.norm(diff, axis=-1)

    income = strengths[None, :] * jnp.maximum(0.0, 1.0 - dist / radii[None, :])
    total = jnp.sum(income, axis=1)
    return jnp.where(alive, total, 0.0)
