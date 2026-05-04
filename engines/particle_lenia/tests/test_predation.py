"""Tests for predation / energy transfer between genetically distant particles.

When two particles are within SPH range and their genome L2 distance exceeds
predation_genome_threshold, the more energetic particle drains energy from
the less energetic one at a rate of predation_rate * kernel_weight per step.

The transfer is zero-sum (energy moves, never created or destroyed within a
predation event). Mass is NOT affected by predation.

These tests will FAIL until the feature is implemented in step.py and the
predation_genome_threshold / predation_rate parameters are added to SimConfig.
"""

import jax
import jax.numpy as jnp
import pytest

from engines.particle_lenia.config import SimConfig
from engines.particle_lenia.state import ParticleState, WorldState, init_world
from engines.particle_lenia.step import step
from engines.particle_lenia.spatial import MAX_NEIGHBORS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def total_mass(world: WorldState) -> float:
    p = world.particles
    return float(jnp.sum(p.mass * p.alive) + world.mass_pool)


def total_energy(particles: ParticleState) -> float:
    return float(jnp.sum(particles.energy * particles.alive))


def _make_config(**overrides) -> SimConfig:
    """Base config for predation tests.

    Death and fission are suppressed by extreme thresholds so that
    predation energy changes can be measured in isolation.
    """
    defaults = dict(
        max_particles=16,
        n_channels=16,
        n_genome_channels=8,
        epsilon=0.3,
        dt=0.01,
        world_size=1.0,
        force_strength=1.0,
        energy_income=0.0,              # no background income — isolate predation
        metabolic_cost_per_mass=0.0,    # no metabolic drain — isolate predation
        fission_energy_threshold=1e6,   # prevent fission
        fission_energy_cost=50.0,
        fission_mass_ratio=0.5,
        mutation_std=0.01,
        death_energy_threshold=-1e6,    # prevent death
        genome_affinity_radius=0.5,
        predation_genome_threshold=1.0,
        predation_rate=0.1,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


def _two_particle_setup(
    genome_a,
    genome_b,
    energy_a=2.0,
    energy_b=1.0,
    separation=0.15,
    config=None,
):
    """Create a ParticleState with exactly 2 alive particles and a
    hand-crafted neighbors array so we bypass spatial hashing.

    Particle 0 has energy_a, particle 1 has energy_b.
    Genomes are placed in the first n_genome_channels of state.

    Returns (WorldState, config, neighbors).
    """
    if config is None:
        config = _make_config()

    N = config.max_particles
    C = config.n_channels
    D = config.dim
    G = config.n_genome_channels

    assert separation < config.epsilon, "particles must be within SPH range"

    pos = jnp.zeros((N, D))
    pos = pos.at[0].set(jnp.array([0.4, 0.5]))
    pos = pos.at[1].set(jnp.array([0.4 + separation, 0.5]))

    vel = jnp.zeros((N, D))

    state = jnp.zeros((N, C))
    genome_a_full = jnp.zeros(G).at[:len(genome_a)].set(
        jnp.array(genome_a, dtype=jnp.float32)
    )
    genome_b_full = jnp.zeros(G).at[:len(genome_b)].set(
        jnp.array(genome_b, dtype=jnp.float32)
    )
    state = state.at[0, :G].set(genome_a_full)
    state = state.at[1, :G].set(genome_b_full)

    mass = jnp.zeros(N).at[0].set(0.5).at[1].set(0.5)
    energy = jnp.zeros(N).at[0].set(energy_a).at[1].set(energy_b)
    alive = jnp.zeros(N, dtype=bool).at[0].set(True).at[1].set(True)
    age = jnp.zeros(N, dtype=jnp.int32)
    lineage_id = jnp.arange(N, dtype=jnp.int32)
    parent_id = jnp.full(N, -1, dtype=jnp.int32)

    particles = ParticleState(
        pos=pos, vel=vel, state=state, mass=mass, energy=energy,
        alive=alive, age=age, lineage_id=lineage_id, parent_id=parent_id,
    )

    # Hand-craft neighbors: particle 0 sees particle 1 and vice versa.
    neighbors = jnp.full((N, MAX_NEIGHBORS), -1, dtype=jnp.int32)
    neighbors = neighbors.at[0, 0].set(1)
    neighbors = neighbors.at[1, 0].set(0)

    world = WorldState(
        particles=particles,
        mass_pool=jnp.array(0.0),
        next_id=jnp.array(N, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
    )

    return world, config, neighbors


def _step_once(world, config):
    """Run one step with a fixed RNG key."""
    return step(world, config, jax.random.PRNGKey(0))


# ---------------------------------------------------------------------------
# Test 1: No predation between kin
# ---------------------------------------------------------------------------

class TestNoPredationBetweenKin:
    """Two particles with identical genomes should never transfer energy
    via predation, regardless of their energy difference."""

    def test_identical_genomes_no_energy_transfer(self):
        genome = [0.5] * 8
        world, config, _ = _two_particle_setup(
            genome, genome, energy_a=5.0, energy_b=1.0,
        )

        world_after = _step_once(world, config)

        e0_before = float(world.particles.energy[0])
        e1_before = float(world.particles.energy[1])
        e0_after = float(world_after.particles.energy[0])
        e1_after = float(world_after.particles.energy[1])

        # With zero income and zero metabolic cost, energies should be
        # unchanged if no predation occurs.  (Forces move particles but
        # do not change energy.)
        assert abs(e0_after - e0_before) < 1e-5, (
            f"Kin particle 0 energy changed: {e0_before:.6f} -> {e0_after:.6f}"
        )
        assert abs(e1_after - e1_before) < 1e-5, (
            f"Kin particle 1 energy changed: {e1_before:.6f} -> {e1_after:.6f}"
        )

    def test_zero_genome_distance_no_transfer(self):
        """Even with large energy asymmetry, genome distance 0 => no predation."""
        genome = [0.0] * 8
        world, config, _ = _two_particle_setup(
            genome, genome, energy_a=100.0, energy_b=0.01,
        )

        world_after = _step_once(world, config)

        delta_0 = abs(float(world_after.particles.energy[0]) - 100.0)
        delta_1 = abs(float(world_after.particles.energy[1]) - 0.01)

        assert delta_0 < 1e-5, (
            f"Energy should not move between identical genomes, "
            f"particle 0 delta = {delta_0:.8f}"
        )
        assert delta_1 < 1e-5, (
            f"Energy should not move between identical genomes, "
            f"particle 1 delta = {delta_1:.8f}"
        )


# ---------------------------------------------------------------------------
# Test 2: Predation occurs between strangers
# ---------------------------------------------------------------------------

class TestPredationOccurs:
    """Two particles with genome distance > threshold should transfer
    energy from the weaker to the stronger."""

    def test_high_energy_particle_gains(self):
        # Genome distance = sqrt(8 * 1^2) ~ 2.83, well above threshold of 1.0
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])
        e1_after = float(world_after.particles.energy[1])

        # Particle 0 (higher energy) should gain energy
        assert e0_after > 5.0, (
            f"Predator (higher energy) should gain energy: "
            f"before=5.0, after={e0_after:.6f}"
        )
        # Particle 1 (lower energy) should lose energy
        assert e1_after < 1.0, (
            f"Prey (lower energy) should lose energy: "
            f"before=1.0, after={e1_after:.6f}"
        )

    def test_energy_flows_from_weak_to_strong(self):
        """Verify directionality: energy always goes predator -> prey,
        even if we swap which particle has more energy."""
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8

        # Now particle 1 is the predator (higher energy)
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=0.5, energy_b=3.0,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])
        e1_after = float(world_after.particles.energy[1])

        # Particle 1 (higher energy = predator) gains
        assert e1_after > 3.0, (
            f"Predator (particle 1) should gain: before=3.0, after={e1_after:.6f}"
        )
        # Particle 0 (lower energy = prey) loses
        assert e0_after < 0.5, (
            f"Prey (particle 0) should lose: before=0.5, after={e0_after:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 3: Zero-sum energy transfer
# ---------------------------------------------------------------------------

class TestPredationZeroSum:
    """Total energy of a predator-prey pair must be conserved within a
    single predation event (energy moves, never created or destroyed)."""

    def test_pair_energy_conserved(self):
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        total_before = float(world.particles.energy[0]) + float(world.particles.energy[1])

        world_after = _step_once(world, config)

        total_after = (
            float(world_after.particles.energy[0])
            + float(world_after.particles.energy[1])
        )

        assert abs(total_after - total_before) < 1e-5, (
            f"Predation must be zero-sum: total before={total_before:.8f}, "
            f"total after={total_after:.8f}, diff={total_after - total_before:.8f}"
        )

    def test_pair_energy_conserved_various_ratios(self):
        """Zero-sum holds regardless of the energy ratio between particles."""
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8

        for ea, eb in [(10.0, 0.1), (1.0, 0.999), (50.0, 1.0)]:
            world, config, _ = _two_particle_setup(
                genome_a, genome_b, energy_a=ea, energy_b=eb,
            )
            total_before = ea + eb

            world_after = _step_once(world, config)

            total_after = (
                float(world_after.particles.energy[0])
                + float(world_after.particles.energy[1])
            )
            assert abs(total_after - total_before) < 1e-4, (
                f"Zero-sum violated for ({ea}, {eb}): "
                f"before={total_before:.8f}, after={total_after:.8f}"
            )


# ---------------------------------------------------------------------------
# Test 4: No predation below threshold
# ---------------------------------------------------------------------------

class TestPredationThreshold:
    """Genome distance just below predation_genome_threshold should result
    in zero energy transfer."""

    def test_just_below_threshold_no_transfer(self):
        # predation_genome_threshold = 1.0
        # Place all distance in channel 0: genome_b[0] = 0.99
        # L2 distance = 0.99, just below 1.0
        genome_a = [0.0] * 8
        genome_b = [0.0] * 8
        genome_b[0] = 0.99  # distance = 0.99 < 1.0

        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])
        e1_after = float(world_after.particles.energy[1])

        assert abs(e0_after - 5.0) < 1e-5, (
            f"No predation expected below threshold, but particle 0 energy "
            f"changed: 5.0 -> {e0_after:.6f}"
        )
        assert abs(e1_after - 1.0) < 1e-5, (
            f"No predation expected below threshold, but particle 1 energy "
            f"changed: 1.0 -> {e1_after:.6f}"
        )

    def test_just_above_threshold_does_transfer(self):
        """Genome distance just above threshold should trigger predation."""
        genome_a = [0.0] * 8
        genome_b = [0.0] * 8
        genome_b[0] = 1.01  # distance = 1.01 > 1.0

        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])

        # Particle 0 (predator) should gain at least a tiny amount
        assert e0_after > 5.0, (
            f"Expected predation just above threshold, but particle 0 energy "
            f"did not increase: 5.0 -> {e0_after:.6f}"
        )

    def test_threshold_zero_means_all_strangers_predate(self):
        """With threshold=0, even tiny genome differences trigger predation."""
        genome_a = [0.0] * 8
        genome_b = [0.0] * 8
        genome_b[0] = 0.01  # tiny distance = 0.01

        config = _make_config(predation_genome_threshold=0.0)
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
            config=config,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])

        assert e0_after > 5.0, (
            f"With threshold=0, even tiny genome distance should trigger "
            f"predation, but particle 0 energy unchanged: {e0_after:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 5: Predation respects SPH range
# ---------------------------------------------------------------------------

class TestPredationSPHRange:
    """Particles with different genomes but outside epsilon range should
    not exchange energy via predation."""

    def test_outside_epsilon_no_predation(self):
        config = _make_config(epsilon=0.3)

        N = config.max_particles
        C = config.n_channels
        D = config.dim
        G = config.n_genome_channels

        # Place particles far apart (separation >> epsilon)
        separation = 0.6  # well beyond epsilon=0.3

        pos = jnp.zeros((N, D))
        pos = pos.at[0].set(jnp.array([0.2, 0.5]))
        pos = pos.at[1].set(jnp.array([0.2 + separation, 0.5]))

        state = jnp.zeros((N, C))
        # Very different genomes — would trigger predation if close
        state = state.at[0, :G].set(0.0)
        state = state.at[1, :G].set(1.0)

        mass = jnp.zeros(N).at[0].set(0.5).at[1].set(0.5)
        energy = jnp.zeros(N).at[0].set(5.0).at[1].set(1.0)
        alive = jnp.zeros(N, dtype=bool).at[0].set(True).at[1].set(True)

        particles = ParticleState(
            pos=pos,
            vel=jnp.zeros((N, D)),
            state=state,
            mass=mass,
            energy=energy,
            alive=alive,
            age=jnp.zeros(N, dtype=jnp.int32),
            lineage_id=jnp.arange(N, dtype=jnp.int32),
            parent_id=jnp.full(N, -1, dtype=jnp.int32),
        )

        # Empty neighbor lists — particles are too far apart
        neighbors = jnp.full((N, MAX_NEIGHBORS), -1, dtype=jnp.int32)

        world = WorldState(
            particles=particles,
            mass_pool=jnp.array(0.0),
            next_id=jnp.array(N, dtype=jnp.int32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])
        e1_after = float(world_after.particles.energy[1])

        assert abs(e0_after - 5.0) < 1e-5, (
            f"No predation expected outside SPH range, but particle 0 energy "
            f"changed: 5.0 -> {e0_after:.6f}"
        )
        assert abs(e1_after - 1.0) < 1e-5, (
            f"No predation expected outside SPH range, but particle 1 energy "
            f"changed: 1.0 -> {e1_after:.6f}"
        )

    def test_within_epsilon_does_predate(self):
        """Confirm that at the same genome distance, being within epsilon
        DOES produce predation (control for the range test above)."""
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8
        # Default separation=0.15 is within epsilon=0.3
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        world_after = _step_once(world, config)

        e0_after = float(world_after.particles.energy[0])

        assert e0_after > 5.0, (
            f"Within SPH range with distant genomes should trigger predation, "
            f"but particle 0 energy unchanged: {e0_after:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Mass still conserved with predation active
# ---------------------------------------------------------------------------

class TestMassConservationWithPredation:
    """Total mass must remain constant even with predation transferring
    energy between particles over many steps."""

    def test_100_steps_mass_conserved(self):
        config = _make_config(
            max_particles=128,
            energy_income=0.01,
            metabolic_cost_per_mass=0.001,
            fission_energy_threshold=2.0,
            fission_energy_cost=1.0,
            death_energy_threshold=0.0,
            predation_genome_threshold=1.0,
            predation_rate=0.1,
        )
        world = init_world(config, n_initial=32, rng_key=jax.random.PRNGKey(42))
        mass_initial = total_mass(world)

        rng = jax.random.PRNGKey(99)
        w = world
        for _ in range(100):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved over 100 steps with predation: "
            f"{mass_initial:.10f} -> {mass_final:.10f}"
        )

    def test_mass_unaffected_by_predation_pair(self):
        """In a two-particle predation event, both masses should be
        exactly unchanged — predation only moves energy, not mass."""
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8
        world, config, _ = _two_particle_setup(
            genome_a, genome_b, energy_a=5.0, energy_b=1.0,
        )

        mass_0_before = float(world.particles.mass[0])
        mass_1_before = float(world.particles.mass[1])

        world_after = _step_once(world, config)

        mass_0_after = float(world_after.particles.mass[0])
        mass_1_after = float(world_after.particles.mass[1])

        assert abs(mass_0_after - mass_0_before) < 1e-8, (
            f"Predation should not change mass: particle 0 mass "
            f"{mass_0_before:.10f} -> {mass_0_after:.10f}"
        )
        assert abs(mass_1_after - mass_1_before) < 1e-8, (
            f"Predation should not change mass: particle 1 mass "
            f"{mass_1_before:.10f} -> {mass_1_after:.10f}"
        )


# ---------------------------------------------------------------------------
# Test 7: Predation drives extinction
# ---------------------------------------------------------------------------

class TestPredationDrivesExtinction:
    """A dominant species (high energy, distinct genome) should be able to
    drive a weaker species toward death through sustained predation."""

    def test_weaker_species_dies_out(self):
        N = 128
        n_per_species = 20

        config = _make_config(
            max_particles=N,
            epsilon=0.3,
            dt=0.005,
            world_size=1.0,
            force_strength=1.0,
            energy_income=0.001,           # tiny trickle — not enough to offset predation
            metabolic_cost_per_mass=0.0001,
            fission_energy_threshold=1e6,  # no fission — population only decreases
            death_energy_threshold=0.0,    # die at zero energy
            genome_affinity_radius=0.5,
            predation_genome_threshold=1.0,
            predation_rate=0.5,            # aggressive predation
        )

        D = config.dim
        C = config.n_channels
        G = config.n_genome_channels

        rng = jax.random.PRNGKey(314)
        k1, k2 = jax.random.split(rng)

        # Species A (dominant): genome all 0.0, high starting energy
        # Species B (weak):     genome all 1.0, low starting energy
        # Interleave spatially so they are within SPH range of each other.
        pos = jnp.zeros((N, D))
        pos = pos.at[:n_per_species].set(
            jax.random.uniform(k1, (n_per_species, D)) * 0.4 + 0.3
        )
        pos = pos.at[n_per_species:2 * n_per_species].set(
            jax.random.uniform(k2, (n_per_species, D)) * 0.4 + 0.3
        )

        state = jnp.zeros((N, C))
        # Species A: genome = 0.0 (already zeros)
        # Species B: genome = 1.0
        state = state.at[n_per_species:2 * n_per_species, :G].set(1.0)

        alive = jnp.zeros(N, dtype=bool)
        alive = alive.at[:2 * n_per_species].set(True)

        mass_per = 1.0 / (2 * n_per_species)
        mass = jnp.where(alive, mass_per, 0.0)

        # Species A starts with much more energy
        energy = jnp.zeros(N)
        energy = energy.at[:n_per_species].set(10.0)
        energy = energy.at[n_per_species:2 * n_per_species].set(0.5)

        particles = ParticleState(
            pos=pos,
            vel=jnp.zeros((N, D)),
            state=state,
            mass=mass,
            energy=energy,
            alive=alive,
            age=jnp.zeros(N, dtype=jnp.int32),
            lineage_id=jnp.arange(N, dtype=jnp.int32),
            parent_id=jnp.full(N, -1, dtype=jnp.int32),
        )

        world = WorldState(
            particles=particles,
            mass_pool=jnp.array(0.0),
            next_id=jnp.array(N, dtype=jnp.int32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

        species_b_alive_initial = int(jnp.sum(
            world.particles.alive[n_per_species:2 * n_per_species]
        ))
        assert species_b_alive_initial == n_per_species

        # Run simulation
        rng = jax.random.PRNGKey(271)
        w = world
        for _ in range(500):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        species_b_alive_final = int(jnp.sum(
            w.particles.alive[n_per_species:2 * n_per_species]
        ))

        assert species_b_alive_final < species_b_alive_initial, (
            f"Predation should drive weak species toward extinction: "
            f"species B alive {species_b_alive_initial} -> {species_b_alive_final}"
        )

    def test_dominant_species_survives(self):
        """The dominant species (higher energy) should largely survive
        while predating the weaker species."""
        N = 64
        n_per_species = 12

        config = _make_config(
            max_particles=N,
            epsilon=0.3,
            dt=0.005,
            world_size=1.0,
            force_strength=1.0,
            energy_income=0.001,
            metabolic_cost_per_mass=0.0001,
            fission_energy_threshold=1e6,
            death_energy_threshold=0.0,
            predation_genome_threshold=1.0,
            predation_rate=0.5,
        )

        D = config.dim
        C = config.n_channels
        G = config.n_genome_channels

        rng = jax.random.PRNGKey(159)
        k1, k2 = jax.random.split(rng)

        pos = jnp.zeros((N, D))
        pos = pos.at[:n_per_species].set(
            jax.random.uniform(k1, (n_per_species, D)) * 0.3 + 0.35
        )
        pos = pos.at[n_per_species:2 * n_per_species].set(
            jax.random.uniform(k2, (n_per_species, D)) * 0.3 + 0.35
        )

        state = jnp.zeros((N, C))
        state = state.at[n_per_species:2 * n_per_species, :G].set(1.0)

        alive = jnp.zeros(N, dtype=bool)
        alive = alive.at[:2 * n_per_species].set(True)

        mass_per = 1.0 / (2 * n_per_species)
        mass = jnp.where(alive, mass_per, 0.0)

        energy = jnp.zeros(N)
        energy = energy.at[:n_per_species].set(10.0)         # dominant
        energy = energy.at[n_per_species:2 * n_per_species].set(0.5)  # weak

        particles = ParticleState(
            pos=pos,
            vel=jnp.zeros((N, D)),
            state=state,
            mass=mass,
            energy=energy,
            alive=alive,
            age=jnp.zeros(N, dtype=jnp.int32),
            lineage_id=jnp.arange(N, dtype=jnp.int32),
            parent_id=jnp.full(N, -1, dtype=jnp.int32),
        )

        world = WorldState(
            particles=particles,
            mass_pool=jnp.array(0.0),
            next_id=jnp.array(N, dtype=jnp.int32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

        rng = jax.random.PRNGKey(265)
        w = world
        for _ in range(300):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        species_a_alive = int(jnp.sum(w.particles.alive[:n_per_species]))
        species_b_alive = int(jnp.sum(
            w.particles.alive[n_per_species:2 * n_per_species]
        ))

        assert species_a_alive > species_b_alive, (
            f"Dominant species should outlast weak species: "
            f"species A alive={species_a_alive}, species B alive={species_b_alive}"
        )
