"""Darwinian lifecycle: fission and death with mass conservation.

Mass invariant: sum(mass * alive) + mass_pool = constant.
Fission splits parent mass (zero-sum). Death deposits mass into pool.
Energy is NOT conserved — it flows in from the environment and is spent
metabolically, creating selection pressure.

Fully vectorized, JIT-compatible (no dynamic shapes). Uses cumsum-based
rank assignment to pair fission candidates with available slots.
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
    """Vectorized, JIT-compatible fission. No dynamic shapes.

    Uses cumsum to rank candidates and available slots, then pairs
    rank-1-candidate with rank-1-slot, rank-2 with rank-2, etc.
    An inverse-scatter maps each child slot to its paired parent.
    """
    N = config.max_particles

    can_fission = particles.alive & (particles.energy > config.fission_energy_threshold)
    available = ~particles.alive

    # 1-indexed rank within each group (0 for non-members)
    cand_rank = jnp.cumsum(can_fission) * can_fission
    slot_rank = jnp.cumsum(available) * available

    n_births = jnp.minimum(jnp.sum(can_fission), jnp.sum(available))

    # Active parents and children this step
    is_parent = can_fission & (cand_rank <= n_births)
    is_child = available & (slot_rank <= n_births)

    # Inverse scatter: rank -> parent index
    # Candidates write their index to their rank position.
    # Non-candidates all write to rank 0 (harmless — never read).
    parent_at_rank = jnp.zeros(N + 1, dtype=jnp.int32)
    parent_at_rank = parent_at_rank.at[cand_rank].set(jnp.arange(N, dtype=jnp.int32))

    # Each child slot looks up its paired parent by rank
    my_parent = parent_at_rank[slot_rank]  # garbage for non-children, masked below

    # --- Child properties ---
    k1, k2 = jax.random.split(rng_key)

    child_mass = particles.mass[my_parent] * config.fission_mass_ratio
    child_pos = (
        particles.pos[my_parent]
        + jax.random.normal(k1, (N, config.dim)) * config.epsilon * 0.1
    ) % config.world_size
    child_state = particles.state[my_parent]
    child_state = child_state.at[:, :config.n_genome_channels].add(
        jax.random.normal(k2, (N, config.n_genome_channels)) * config.mutation_std
    )
    child_energy = jnp.full(N, config.fission_energy_cost * 0.5)
    child_lineage = next_id + slot_rank - 1
    child_parent_lineage = particles.lineage_id[my_parent]

    # --- Merge: parent / child / unchanged ---
    new_mass = jnp.where(is_parent, particles.mass * (1.0 - config.fission_mass_ratio),
               jnp.where(is_child, child_mass, particles.mass))
    new_energy = jnp.where(is_parent, particles.energy - config.fission_energy_cost,
                 jnp.where(is_child, child_energy, particles.energy))
    new_pos = jnp.where(is_child[:, None], child_pos, particles.pos)
    new_vel = jnp.where(is_child[:, None], jnp.zeros_like(particles.vel), particles.vel)
    new_state = jnp.where(is_child[:, None], child_state, particles.state)
    new_alive = particles.alive | is_child
    new_age = jnp.where(is_child, 0, particles.age)
    new_lineage = jnp.where(is_child, child_lineage, particles.lineage_id)
    new_parent_id = jnp.where(is_child, child_parent_lineage, particles.parent_id)

    return ParticleState(
        pos=new_pos, vel=new_vel, state=new_state, mass=new_mass,
        energy=new_energy, alive=new_alive, age=new_age,
        lineage_id=new_lineage, parent_id=new_parent_id,
    ), next_id + n_births
