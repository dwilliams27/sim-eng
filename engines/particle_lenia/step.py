"""Full simulation step: perception -> forces -> integration -> lifecycle."""

import jax
import jax.numpy as jnp

from .state import WorldState
from .forces import compute_forces
from .replication import apply_death, attempt_fission


def step(world: WorldState, config, rng_key) -> WorldState:
    """Advance the simulation by one timestep.

    Order: forces -> integrate -> energy bookkeeping -> death -> fission.
    Mass invariant is maintained across all stages.
    """
    particles = world.particles

    # --- Physics ---
    forces = compute_forces(particles, config)

    # Semi-implicit Euler
    new_vel = particles.vel + config.dt * forces
    new_pos = particles.pos + config.dt * new_vel
    new_pos = new_pos % config.world_size  # periodic

    # Apply alive mask
    new_vel = jnp.where(particles.alive[:, None], new_vel, 0.0)
    new_pos = jnp.where(particles.alive[:, None], new_pos, particles.pos)

    # --- Energy ---
    new_energy = (
        particles.energy
        + config.energy_income
        - config.metabolic_cost_per_mass * particles.mass
    )
    new_energy = jnp.where(particles.alive, new_energy, 0.0)

    # Age
    new_age = particles.age + particles.alive.astype(jnp.int32)

    particles = particles._replace(
        pos=new_pos, vel=new_vel, energy=new_energy, age=new_age,
    )

    # --- Lifecycle ---
    rng_key, k1, k2 = jax.random.split(rng_key, 3)
    particles, released_mass = apply_death(particles, config)
    particles, new_next_id = attempt_fission(particles, config, k2, world.next_id)

    return WorldState(
        particles=particles,
        mass_pool=world.mass_pool + released_mass,
        next_id=new_next_id,
        step_count=world.step_count + 1,
    )
