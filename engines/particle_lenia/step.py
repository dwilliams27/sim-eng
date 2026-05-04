"""Full simulation step — single JIT compilation unit.

The entire step (spatial hashing, SPH forces, integration, energy,
death, fission) compiles into one XLA program. First call triggers
JIT compilation (~5-10s), then each subsequent step is a single
kernel dispatch.
"""

import functools

import jax
import jax.numpy as jnp

from .state import WorldState
from .spatial import find_neighbors
from .forces import compute_forces
from .kernels import poly6_2d
from .replication import apply_death, attempt_fission

_VEL_DAMPING = 0.98


def _compute_predation(particles, config, neighbors):
    """Compute per-particle energy change from predation. Zero-sum per pair.

    For each neighboring pair (i, j) with genome L2 distance exceeding
    predation_genome_threshold, energy flows from the lower-energy
    particle to the higher-energy one.  The transfer uses a tanh
    formulation so that for pair (i, j) the amount seen by i is exactly
    the negative of the amount seen by j, guaranteeing zero-sum.
    """
    G = config.n_genome_channels
    eps = config.epsilon
    ws = config.world_size

    safe = jnp.maximum(neighbors, 0)          # (N, K)
    valid = neighbors >= 0                     # (N, K)

    # Genome L2 distances
    genome = particles.state[:, :G]            # (N, G)
    genome_i = genome[:, None, :]              # (N, 1, G)
    genome_j = genome[safe]                    # (N, K, G)
    d_genome = jnp.sqrt(
        jnp.sum((genome_i - genome_j) ** 2, axis=-1) + 1e-12
    )                                          # (N, K)

    # Predation mask: genome distance > threshold, valid neighbor, neighbor alive
    can_predate = (
        valid
        & (d_genome > config.predation_genome_threshold)
        & particles.alive[safe]
    )

    # Poly6 kernel weight for smooth distance falloff
    r_vec = particles.pos[safe] - particles.pos[:, None, :]   # (N, K, D)
    r_vec = r_vec - ws * jnp.round(r_vec / ws)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)       # (N, K)
    W = poly6_2d(r_sq, eps)                    # (N, K)

    # Energy difference: positive means i has more energy than j
    e_diff = particles.energy[:, None] - particles.energy[safe]  # (N, K)

    # tanh(e_diff) is antisymmetric: tanh(e_i - e_j) = -tanh(e_j - e_i)
    # This guarantees zero-sum per pair.
    transfer = config.predation_rate * W * jnp.tanh(e_diff)
    transfer = jnp.where(can_predate, transfer, 0.0)

    # Net energy change for particle i
    delta_energy = jnp.sum(transfer, axis=1)   # (N,)

    return jnp.where(particles.alive, delta_energy, 0.0)


@functools.partial(jax.jit, static_argnums=(1,))
def step(world: WorldState, config, rng_key) -> WorldState:
    """Advance the simulation by one timestep.

    Mass invariant: sum(mass * alive) + mass_pool = constant.
    """
    particles = world.particles

    # --- Spatial hashing + SPH forces + integration ---
    neighbors = find_neighbors(
        particles.pos, particles.alive, config.epsilon, config.world_size)
    forces = compute_forces(particles, config, neighbors)

    new_vel = particles.vel * _VEL_DAMPING + config.dt * forces
    new_pos = (particles.pos + config.dt * new_vel) % config.world_size
    new_vel = jnp.where(particles.alive[:, None], new_vel, 0.0)
    new_pos = jnp.where(particles.alive[:, None], new_pos, particles.pos)

    # --- Energy ---
    if world.resource_centers is not None:
        resource_income, per_patch_consumption = _resource_energy(
            particles.pos, particles.alive,
            world.resource_centers, world.resource_radii,
            world.resource_strengths, world.resource_levels,
            config.world_size,
        )
        # Update resource levels: deplete, regenerate, clamp
        new_levels = world.resource_levels - config.resource_depletion_rate * per_patch_consumption
        new_levels = new_levels + config.resource_regen_rate
        new_levels = jnp.clip(new_levels, 0.0, 1.0)
    else:
        resource_income = 0.0
        new_levels = None

    new_energy = (
        particles.energy
        + config.energy_income
        + resource_income
        - config.metabolic_cost_per_mass * particles.mass
    )
    new_energy = jnp.where(particles.alive, new_energy, 0.0)

    # --- Predation ---
    predation_delta = _compute_predation(particles, config, neighbors)
    new_energy = new_energy + predation_delta

    new_age = particles.age + particles.alive.astype(jnp.int32)

    particles = particles._replace(
        pos=new_pos, vel=new_vel, energy=new_energy, age=new_age)

    # --- Lifecycle ---
    rng_key, k1, k2 = jax.random.split(rng_key, 3)
    particles, released_mass = apply_death(particles, config)
    particles, new_next_id = attempt_fission(particles, config, k2, world.next_id)

    return world._replace(
        particles=particles,
        mass_pool=world.mass_pool + released_mass,
        next_id=new_next_id,
        step_count=world.step_count + 1,
        resource_levels=new_levels,
    )


def _resource_energy(pos, alive, centers, radii, strengths, resource_levels, world_size):
    """Per-particle energy income from spatial resource patches.

    Returns:
        per_particle_income: (N,) total energy income per particle
        per_patch_consumption: (R,) total energy consumed from each patch
    """
    diff = pos[:, None, :] - centers[None, :, :]
    diff = diff - world_size * jnp.round(diff / world_size)
    dist = jnp.linalg.norm(diff, axis=-1)

    # Effective strength = base_strength * resource_level
    effective_strengths = strengths * resource_levels
    income_per_patch = effective_strengths[None, :] * jnp.maximum(0.0, 1.0 - dist / radii[None, :])  # (N, R)
    # Mask dead particles
    income_per_patch = income_per_patch * alive[:, None]

    per_particle_income = jnp.sum(income_per_patch, axis=1)  # (N,)
    per_patch_consumption = jnp.sum(income_per_patch, axis=0)  # (R,)

    return per_particle_income, per_patch_consumption
