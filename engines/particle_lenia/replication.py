"""Darwinian lifecycle: fission and death with mass conservation.

Mass invariant: sum(mass * alive) + mass_pool = constant.
Fission splits parent mass (zero-sum). Death deposits mass into pool.
Energy is NOT conserved — it flows in from the environment and is spent
metabolically, creating selection pressure.

Note: not JIT-compatible (dynamic shapes in fission). The physics step
is the hot loop; lifecycle events are rare and cheap.
"""

import jax
import jax.numpy as jnp

from .state import ParticleState


def apply_death(particles, config):
    """Kill particles with energy at or below threshold.

    Returns:
        particles: updated with newly dead particles
        released_mass: total mass released by deaths this step
    """
    newly_dead = particles.alive & (particles.energy <= config.death_energy_threshold)
    released_mass = jnp.sum(particles.mass * newly_dead)
    new_alive = particles.alive & ~newly_dead

    return particles._replace(
        alive=new_alive,
        vel=jnp.where(new_alive[:, None], particles.vel, 0.0),
        energy=jnp.where(new_alive, particles.energy, 0.0),
    ), released_mass


def attempt_fission(particles, config, rng_key, next_id):
    """Particles with enough energy undergo mass-conserving fission.

    Parent mass splits: child gets fission_mass_ratio, parent keeps the rest.
    Child inherits genome with Gaussian mutation. Placed near parent.

    Returns:
        particles: updated state with new children activated
        next_id: updated next lineage id
    """
    can_fission = particles.alive & (particles.energy > config.fission_energy_threshold)
    available = ~particles.alive

    n_candidates = int(jnp.sum(can_fission))
    n_available = int(jnp.sum(available))
    n_births = min(n_candidates, n_available)

    if n_births == 0:
        return particles, next_id

    # Dynamic indexing (not JIT-safe — see module docstring)
    parent_idx = jnp.where(can_fission)[0][:n_births]
    child_idx = jnp.where(available)[0][:n_births]

    k1, k2 = jax.random.split(rng_key)

    # --- Mass split (conserving) ---
    child_mass = particles.mass[parent_idx] * config.fission_mass_ratio
    parent_new_mass = particles.mass[parent_idx] * (1.0 - config.fission_mass_ratio)

    # --- Position: child near parent ---
    offset = jax.random.normal(k1, (n_births, config.dim)) * config.epsilon * 0.1
    child_pos = (particles.pos[parent_idx] + offset) % config.world_size

    # --- State: inherit genome with mutation, keep phenotype channels ---
    child_state = particles.state[parent_idx]
    genome_noise = (
        jax.random.normal(k2, (n_births, config.n_genome_channels))
        * config.mutation_std
    )
    child_state = child_state.at[:, :config.n_genome_channels].add(genome_noise)

    # --- Energy: parent pays cost, child gets a fraction ---
    parent_new_energy = particles.energy[parent_idx] - config.fission_energy_cost
    child_energy = jnp.full(n_births, config.fission_energy_cost * 0.5)

    # --- Lineage ---
    child_lineage = jnp.arange(n_births, dtype=jnp.int32) + next_id
    child_parent = particles.lineage_id[parent_idx]

    # --- Apply all updates ---
    new_mass = particles.mass.at[parent_idx].set(parent_new_mass)
    new_mass = new_mass.at[child_idx].set(child_mass)

    new_pos = particles.pos.at[child_idx].set(child_pos)
    new_vel = particles.vel.at[child_idx].set(jnp.zeros((n_births, config.dim)))
    new_state = particles.state.at[child_idx].set(child_state)

    new_energy = particles.energy.at[parent_idx].set(parent_new_energy)
    new_energy = new_energy.at[child_idx].set(child_energy)

    new_alive = particles.alive.at[child_idx].set(True)
    new_age = particles.age.at[child_idx].set(0)
    new_lineage = particles.lineage_id.at[child_idx].set(child_lineage)
    new_parent = particles.parent_id.at[child_idx].set(child_parent)

    return ParticleState(
        pos=new_pos, vel=new_vel, state=new_state, mass=new_mass,
        energy=new_energy, alive=new_alive, age=new_age,
        lineage_id=new_lineage, parent_id=new_parent,
    ), next_id + n_births
