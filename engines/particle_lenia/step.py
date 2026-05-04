"""Full simulation step: perception -> forces -> integration -> lifecycle."""

import jax
import jax.numpy as jnp

from .state import WorldState
from .forces import compute_forces
from .replication import apply_death, attempt_fission

# Velocity damping per step — prevents energy blowup in Euler integration
_VEL_DAMPING = 0.98


def step(world: WorldState, config, rng_key) -> WorldState:
    """Advance the simulation by one timestep.

    Order: forces -> integrate -> energy bookkeeping -> death -> fission.
    Mass invariant is maintained across all stages.
    """
    particles = world.particles

    # --- Physics ---
    forces = compute_forces(particles, config)

    # Semi-implicit Euler with damping
    new_vel = particles.vel * _VEL_DAMPING + config.dt * forces
    new_pos = particles.pos + config.dt * new_vel
    new_pos = new_pos % config.world_size  # periodic

    # Apply alive mask
    new_vel = jnp.where(particles.alive[:, None], new_vel, 0.0)
    new_pos = jnp.where(particles.alive[:, None], new_pos, particles.pos)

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
        particles.energy
        + config.energy_income   # base trickle
        + resource_income        # spatial resource bonus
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

    return world._replace(
        particles=particles,
        mass_pool=world.mass_pool + released_mass,
        next_id=new_next_id,
        step_count=world.step_count + 1,
    )


def _resource_energy(pos, alive, centers, radii, strengths, world_size):
    """Per-particle energy income from spatial resource patches.

    Linear falloff from patch center to edge. Uses minimum-image
    convention for periodic boundaries.
    """
    # pos: (N, D), centers: (R, D)
    diff = pos[:, None, :] - centers[None, :, :]      # (N, R, D)
    diff = diff - world_size * jnp.round(diff / world_size)  # periodic
    dist = jnp.linalg.norm(diff, axis=-1)              # (N, R)

    income = strengths[None, :] * jnp.maximum(0.0, 1.0 - dist / radii[None, :])
    total = jnp.sum(income, axis=1)  # (N,)
    return jnp.where(alive, total, 0.0)
