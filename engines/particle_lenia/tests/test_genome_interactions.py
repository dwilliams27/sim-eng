"""Tests for genome-dependent interaction forces.

Particles with similar genomes (kin) should attract; particles with
different genomes (strangers) should repel. The crossover is controlled
by config.genome_affinity_radius.

These tests will FAIL until the feature is implemented in forces.py
and the genome_affinity_radius parameter is added to SimConfig.
"""

import jax
import jax.numpy as jnp
import pytest

from engines.particle_lenia.config import SimConfig
from engines.particle_lenia.state import ParticleState, WorldState, init_world
from engines.particle_lenia.forces import compute_forces
from engines.particle_lenia.step import step


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def total_mass(world: WorldState) -> float:
    p = world.particles
    return float(jnp.sum(p.mass * p.alive) + world.mass_pool)


def _make_config(**overrides) -> SimConfig:
    """Base config for genome interaction tests."""
    defaults = dict(
        max_particles=16,
        n_channels=16,
        n_genome_channels=8,
        epsilon=0.3,
        dt=0.01,
        world_size=1.0,
        force_strength=1.0,
        energy_income=0.005,
        metabolic_cost_per_mass=0.001,
        fission_energy_threshold=100.0,   # prevent fission in force tests
        fission_energy_cost=50.0,
        fission_mass_ratio=0.5,
        mutation_std=0.01,
        death_energy_threshold=-100.0,    # prevent death in force tests
        genome_affinity_radius=0.5,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


def _two_particle_setup(genome_a, genome_b, separation=0.15, config=None):
    """Create a ParticleState with exactly 2 alive particles and a
    hand-crafted neighbors array so we bypass spatial hashing.

    Particles are placed along the x-axis, separated by `separation`.
    Both within SPH range (separation < config.epsilon).

    Returns (particles, config, neighbors).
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
    genome_a_full = jnp.zeros(G).at[:len(genome_a)].set(jnp.array(genome_a, dtype=jnp.float32))
    genome_b_full = jnp.zeros(G).at[:len(genome_b)].set(jnp.array(genome_b, dtype=jnp.float32))
    state = state.at[0, :G].set(genome_a_full)
    state = state.at[1, :G].set(genome_b_full)

    mass = jnp.zeros(N).at[0].set(0.5).at[1].set(0.5)
    energy = jnp.zeros(N).at[0].set(1.0).at[1].set(1.0)
    alive = jnp.zeros(N, dtype=bool).at[0].set(True).at[1].set(True)
    age = jnp.zeros(N, dtype=jnp.int32)
    lineage_id = jnp.arange(N, dtype=jnp.int32)
    parent_id = jnp.full(N, -1, dtype=jnp.int32)

    particles = ParticleState(
        pos=pos, vel=vel, state=state, mass=mass, energy=energy,
        alive=alive, age=age, lineage_id=lineage_id, parent_id=parent_id,
    )

    # Hand-craft neighbors: particle 0 sees particle 1 and vice versa.
    # All other slots are -1 (empty).
    from engines.particle_lenia.spatial import MAX_NEIGHBORS
    neighbors = jnp.full((N, MAX_NEIGHBORS), -1, dtype=jnp.int32)
    neighbors = neighbors.at[0, 0].set(1)
    neighbors = neighbors.at[1, 0].set(0)

    return particles, config, neighbors


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return _make_config()


# ---------------------------------------------------------------------------
# Test 1: Kin attraction
# ---------------------------------------------------------------------------

class TestKinAttraction:
    """Two particles with identical genomes should attract each other."""

    def test_identical_genomes_attract(self):
        genome = [0.5] * 8
        particles, config, neighbors = _two_particle_setup(genome, genome)

        forces = compute_forces(particles, config, neighbors)

        f0 = forces[0]  # force on particle 0
        f1 = forces[1]  # force on particle 1

        # Particle 1 is to the RIGHT of particle 0.
        # Attraction means: f0 should point right (+x), f1 should point left (-x).
        assert f0[0] > 0, (
            f"Particle 0 should be attracted toward particle 1 (+x), got f0_x={float(f0[0]):.6f}"
        )
        assert f1[0] < 0, (
            f"Particle 1 should be attracted toward particle 0 (-x), got f1_x={float(f1[0]):.6f}"
        )

    def test_kin_attraction_at_different_separations(self):
        """Kin attraction should hold at various distances within SPH range."""
        genome = [0.3, 0.7, 0.1, 0.9, 0.5, 0.2, 0.8, 0.4]
        for sep in [0.05, 0.10, 0.20]:
            particles, config, neighbors = _two_particle_setup(genome, genome, separation=sep)
            forces = compute_forces(particles, config, neighbors)
            # Force on particle 0 should have a positive x-component (toward particle 1)
            assert forces[0, 0] > 0, (
                f"No kin attraction at separation={sep}, f0_x={float(forces[0, 0]):.6f}"
            )


# ---------------------------------------------------------------------------
# Test 2: Stranger repulsion
# ---------------------------------------------------------------------------

class TestStrangerRepulsion:
    """Two particles with very different genomes should repel each other."""

    def test_distant_genomes_repel(self):
        genome_a = [0.0] * 8
        genome_b = [1.0] * 8
        particles, config, neighbors = _two_particle_setup(genome_a, genome_b)

        forces = compute_forces(particles, config, neighbors)

        f0 = forces[0]
        f1 = forces[1]

        # Particle 1 is to the right of particle 0.
        # Repulsion means: f0 should point left (-x), f1 should point right (+x).
        assert f0[0] < 0, (
            f"Particle 0 should be repelled from stranger (-x), got f0_x={float(f0[0]):.6f}"
        )
        assert f1[0] > 0, (
            f"Particle 1 should be repelled from stranger (+x), got f1_x={float(f1[0]):.6f}"
        )

    def test_repulsion_stronger_for_more_different_genomes(self):
        """Particles that are more genetically distant should repel harder."""
        genome_a = [0.0] * 8

        # Moderately different
        genome_mid = [0.8] * 8
        p_mid, cfg, n_mid = _two_particle_setup(genome_a, genome_mid)
        f_mid = compute_forces(p_mid, cfg, n_mid)

        # Very different
        genome_far = [1.0] * 8
        p_far, _, n_far = _two_particle_setup(genome_a, genome_far)
        f_far = compute_forces(p_far, cfg, n_far)

        # Repulsion on particle 0 should be stronger (more negative x) for genome_far
        repulsion_mid = -float(f_mid[0, 0])
        repulsion_far = -float(f_far[0, 0])
        assert repulsion_far > repulsion_mid, (
            f"More different genomes should repel harder: "
            f"mid={repulsion_mid:.6f}, far={repulsion_far:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 3: Affinity radius crossover
# ---------------------------------------------------------------------------

class TestAffinityRadius:
    """At genome distance == genome_affinity_radius, the genome-modulated
    force component should be approximately zero."""

    def test_crossover_near_zero(self):
        affinity_r = 0.5
        config = _make_config(genome_affinity_radius=affinity_r)

        # Construct genomes whose L2 distance is exactly affinity_r.
        # Place all distance in channel 0: genome_b[0] = genome_a[0] + affinity_r
        genome_a = [0.0] * 8
        genome_b = [0.0] * 8
        genome_b[0] = affinity_r  # ||a - b|| = affinity_r

        particles, config, neighbors = _two_particle_setup(
            genome_a, genome_b, config=config)

        forces = compute_forces(particles, config, neighbors)

        # The genome-modulated component should be near zero at the crossover.
        # We check the x-component of the force on particle 0.
        # Allow a generous tolerance since the density-matching base force
        # is still present and this is the crossover point.
        #
        # Compare against the identical-genome (pure attraction) case to
        # establish that the crossover point is meaningfully different.
        genome_same = [0.0] * 8
        p_same, _, n_same = _two_particle_setup(genome_same, genome_same, config=config)
        f_same = compute_forces(p_same, config, n_same)

        # Also compare against maximum repulsion case
        genome_far = [1.0] * 8
        p_far, _, n_far = _two_particle_setup(genome_a, genome_far, config=config)
        f_far = compute_forces(p_far, config, n_far)

        f_crossover_x = float(forces[0, 0])
        f_attract_x = float(f_same[0, 0])
        f_repel_x = float(f_far[0, 0])

        # The crossover force should be between the attract and repel extremes,
        # and closer to zero modulation than either extreme.
        assert abs(f_crossover_x) < max(abs(f_attract_x), abs(f_repel_x)), (
            f"Crossover force ({f_crossover_x:.6f}) should be smaller in magnitude "
            f"than at least one extreme: attract={f_attract_x:.6f}, repel={f_repel_x:.6f}"
        )

    def test_different_affinity_radii_shift_crossover(self):
        """Changing genome_affinity_radius should change which genome
        distances are attractive vs repulsive."""
        genome_a = [0.0] * 8
        genome_b = [0.3] * 8  # distance = 0.3 * sqrt(8) ~ 0.849

        # With a large affinity radius, this pair should attract (distance < radius)
        config_wide = _make_config(genome_affinity_radius=2.0)
        p_wide, _, n_wide = _two_particle_setup(genome_a, genome_b, config=config_wide)
        f_wide = compute_forces(p_wide, config_wide, n_wide)

        # With a tiny affinity radius, this pair should repel (distance > radius)
        config_narrow = _make_config(genome_affinity_radius=0.1)
        p_narrow, _, n_narrow = _two_particle_setup(genome_a, genome_b, config=config_narrow)
        f_narrow = compute_forces(p_narrow, config_narrow, n_narrow)

        # Wide radius: particle 0 attracted toward particle 1 (+x)
        assert f_wide[0, 0] > 0, (
            f"Wide affinity radius should make this pair attractive, got f0_x={float(f_wide[0, 0]):.6f}"
        )
        # Narrow radius: particle 0 repelled from particle 1 (-x)
        assert f_narrow[0, 0] < 0, (
            f"Narrow affinity radius should make this pair repulsive, got f0_x={float(f_narrow[0, 0]):.6f}"
        )


# ---------------------------------------------------------------------------
# Test 4: Genome distance symmetry (Newton's third law)
# ---------------------------------------------------------------------------

class TestGenomeForceSymmetry:
    """The genome-modulated force magnitude from A->B must equal B->A."""

    def test_force_magnitudes_equal(self):
        genome_a = [0.1, 0.9, 0.3, 0.7, 0.5, 0.2, 0.8, 0.4]
        genome_b = [0.9, 0.1, 0.7, 0.3, 0.5, 0.8, 0.2, 0.6]
        particles, config, neighbors = _two_particle_setup(genome_a, genome_b)

        forces = compute_forces(particles, config, neighbors)

        mag_0 = float(jnp.linalg.norm(forces[0]))
        mag_1 = float(jnp.linalg.norm(forces[1]))

        assert abs(mag_0 - mag_1) < 1e-5, (
            f"Force magnitudes should be equal (Newton's 3rd): "
            f"|F_0|={mag_0:.8f}, |F_1|={mag_1:.8f}"
        )

    def test_forces_opposite_direction(self):
        """Forces on the two particles should be anti-parallel."""
        genome_a = [0.2, 0.8, 0.4, 0.6, 0.1, 0.9, 0.3, 0.7]
        genome_b = [0.8, 0.2, 0.6, 0.4, 0.9, 0.1, 0.7, 0.3]
        particles, config, neighbors = _two_particle_setup(genome_a, genome_b)

        forces = compute_forces(particles, config, neighbors)

        f0 = forces[0]
        f1 = forces[1]

        # Forces should be anti-parallel: f0 + f1 ~ 0
        residual = float(jnp.linalg.norm(f0 + f1))
        scale = float(jnp.linalg.norm(f0)) + 1e-10
        assert residual / scale < 1e-4, (
            f"Forces should be equal and opposite: f0={f0}, f1={f1}, residual={residual:.8f}"
        )

    def test_symmetry_with_asymmetric_genomes(self):
        """Even with very asymmetric genome values, symmetry must hold."""
        genome_a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        genome_b = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        particles, config, neighbors = _two_particle_setup(genome_a, genome_b)

        forces = compute_forces(particles, config, neighbors)

        mag_0 = float(jnp.linalg.norm(forces[0]))
        mag_1 = float(jnp.linalg.norm(forces[1]))

        assert abs(mag_0 - mag_1) < 1e-5, (
            f"Symmetry violated with extreme genomes: "
            f"|F_0|={mag_0:.8f}, |F_1|={mag_1:.8f}"
        )


# ---------------------------------------------------------------------------
# Test 5: Mass conservation with genome-dependent forces
# ---------------------------------------------------------------------------

class TestMassConservationWithGenomeForces:
    """Total mass must still be conserved when genome-dependent forces are active."""

    def test_100_steps_mass_conserved(self):
        config = _make_config(
            max_particles=128,
            genome_affinity_radius=0.5,
            energy_income=0.01,
            metabolic_cost_per_mass=0.001,
            fission_energy_threshold=2.0,
            fission_energy_cost=1.0,
            death_energy_threshold=0.0,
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
            f"Mass not conserved over 100 steps with genome forces: "
            f"{mass_initial:.10f} -> {mass_final:.10f}"
        )

    def test_mass_conserved_with_fission_and_genome_forces(self):
        """Mass conservation must hold even when genome forces cause
        clustering that changes fission dynamics."""
        config = _make_config(
            max_particles=128,
            genome_affinity_radius=0.5,
            energy_income=0.5,
            fission_energy_threshold=0.5,
            fission_energy_cost=0.2,
            death_energy_threshold=-10.0,
        )
        world = init_world(config, n_initial=16, rng_key=jax.random.PRNGKey(7))
        mass_initial = total_mass(world)

        rng = jax.random.PRNGKey(8)
        w = world
        for _ in range(50):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        n_alive = int(jnp.sum(w.particles.alive))
        assert n_alive > 16, f"Expected fission to occur, but alive count is {n_alive}"

        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved through fission+genome forces: "
            f"{mass_initial:.10f} -> {mass_final:.10f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Identical genomes cluster, different genomes separate
# ---------------------------------------------------------------------------

class TestGenomeClustering:
    """Two groups with distinct genomes should spatially separate over time."""

    @staticmethod
    def _avg_pairwise_distance(positions, world_size):
        """Mean pairwise distance with periodic wrapping."""
        diff = positions[:, None, :] - positions[None, :, :]
        diff = diff - world_size * jnp.round(diff / world_size)
        dists = jnp.linalg.norm(diff, axis=-1)
        n = positions.shape[0]
        if n < 2:
            return 0.0
        # Sum upper triangle, divide by number of pairs
        mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
        return float(jnp.sum(dists * mask) / jnp.sum(mask))

    def test_two_groups_separate(self):
        """Place two groups of particles with distinct genomes near each
        other. After ~100 steps, intra-group distance should be smaller
        than inter-group distance (groups separate)."""
        N = 64
        n_per_group = 16
        config = _make_config(
            max_particles=N,
            genome_affinity_radius=0.5,
            force_strength=5.0,
            epsilon=0.3,
            dt=0.005,
            world_size=2.0,
            energy_income=0.1,
            metabolic_cost_per_mass=0.0001,
            fission_energy_threshold=100.0,   # no fission
            death_energy_threshold=-100.0,    # no death
        )

        D = config.dim
        C = config.n_channels
        G = config.n_genome_channels

        rng = jax.random.PRNGKey(123)
        k1, k2, k3, k4 = jax.random.split(rng, 4)

        # Group A: genome all 0.0, placed near (0.8, 1.0)
        # Group B: genome all 1.0, placed near (1.2, 1.0)
        pos = jnp.zeros((N, D))
        pos = pos.at[:n_per_group].set(
            jnp.array([0.8, 1.0]) + jax.random.normal(k1, (n_per_group, D)) * 0.05
        )
        pos = pos.at[n_per_group:2 * n_per_group].set(
            jnp.array([1.2, 1.0]) + jax.random.normal(k2, (n_per_group, D)) * 0.05
        )
        pos = pos % config.world_size

        state = jnp.zeros((N, C))
        # Group A genome = 0.0 (already zeros)
        # Group B genome = 1.0
        state = state.at[n_per_group:2 * n_per_group, :G].set(1.0)

        alive = jnp.zeros(N, dtype=bool)
        alive = alive.at[:2 * n_per_group].set(True)

        mass_per = 1.0 / (2 * n_per_group)
        mass = jnp.where(alive, mass_per, 0.0)
        energy = jnp.where(alive, 1.0, 0.0)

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

        # Run simulation
        rng = jax.random.PRNGKey(456)
        w = world
        for _ in range(100):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        # Measure distances
        pos_a = w.particles.pos[:n_per_group]
        pos_b = w.particles.pos[n_per_group:2 * n_per_group]

        intra_a = self._avg_pairwise_distance(pos_a, config.world_size)
        intra_b = self._avg_pairwise_distance(pos_b, config.world_size)
        intra_avg = (intra_a + intra_b) / 2.0

        # Inter-group: mean distance between all A-B pairs
        diff = pos_a[:, None, :] - pos_b[None, :, :]
        diff = diff - config.world_size * jnp.round(diff / config.world_size)
        inter_avg = float(jnp.mean(jnp.linalg.norm(diff, axis=-1)))

        assert intra_avg < inter_avg, (
            f"Groups should separate: intra-group avg dist={intra_avg:.4f}, "
            f"inter-group avg dist={inter_avg:.4f}"
        )

    def test_identical_genome_group_stays_cohesive(self):
        """A single group of particles with the same genome should remain
        cohesive (not blow apart) under genome-dependent forces."""
        N = 32
        n_particles = 12
        config = _make_config(
            max_particles=N,
            genome_affinity_radius=0.5,
            force_strength=5.0,
            epsilon=0.3,
            dt=0.005,
            world_size=2.0,
            energy_income=0.1,
            metabolic_cost_per_mass=0.0001,
            fission_energy_threshold=100.0,
            death_energy_threshold=-100.0,
        )

        D = config.dim
        C = config.n_channels
        G = config.n_genome_channels

        rng = jax.random.PRNGKey(789)
        k1, k2 = jax.random.split(rng)

        # All particles same genome, clustered near center
        pos = jnp.zeros((N, D))
        pos = pos.at[:n_particles].set(
            jnp.array([1.0, 1.0]) + jax.random.normal(k1, (n_particles, D)) * 0.05
        )

        state = jnp.zeros((N, C))
        state = state.at[:n_particles, :G].set(0.5)  # all same genome

        alive = jnp.zeros(N, dtype=bool).at[:n_particles].set(True)
        mass_per = 1.0 / n_particles
        mass = jnp.where(alive, mass_per, 0.0)
        energy = jnp.where(alive, 1.0, 0.0)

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

        # Measure initial spread
        initial_spread = self._avg_pairwise_distance(
            world.particles.pos[:n_particles], config.world_size)

        rng = jax.random.PRNGKey(101)
        w = world
        for _ in range(50):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        final_spread = self._avg_pairwise_distance(
            w.particles.pos[:n_particles], config.world_size)

        # Cohesive group should not blow apart: final spread should not be
        # dramatically larger than initial spread.
        assert final_spread < initial_spread * 3.0, (
            f"Kin group should stay cohesive: initial spread={initial_spread:.4f}, "
            f"final spread={final_spread:.4f}"
        )
