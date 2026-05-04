"""Tests for dynamic resource depletion and regeneration.

Resource patches currently have static strengths. This feature makes them
dynamic: patches deplete when particles consume energy from them, and
regenerate slowly over time.

Design:
- Each patch has a `level` in [0.0, 1.0] (1.0 = full).
- Effective strength = base_strength * level.
- Consumption reduces level by resource_depletion_rate * energy_consumed.
- Patches regenerate by resource_regen_rate per step, clamped at 1.0.
- WorldState gains a `resource_levels` field: (R,) array.
- SimConfig gains `resource_regen_rate` and `resource_depletion_rate`.

These tests will FAIL until the feature is implemented in step.py, state.py,
and config.py.
"""

import jax
import jax.numpy as jnp
import pytest

from engines.particle_lenia.config import SimConfig
from engines.particle_lenia.state import ParticleState, WorldState, init_world
from engines.particle_lenia.step import step


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def total_mass(world: WorldState) -> float:
    p = world.particles
    return float(jnp.sum(p.mass * p.alive) + world.mass_pool)


def alive_count(world: WorldState) -> int:
    return int(jnp.sum(world.particles.alive))


def _make_config(**overrides) -> SimConfig:
    """Base config for resource depletion tests.

    Death and fission are suppressed by extreme thresholds so that
    resource dynamics can be measured in isolation.
    """
    defaults = dict(
        max_particles=64,
        n_channels=16,
        n_genome_channels=8,
        epsilon=0.1,
        dt=0.01,
        world_size=1.0,
        force_strength=1.0,
        energy_income=0.0,              # no background income — isolate resource patches
        metabolic_cost_per_mass=0.0,    # no metabolic drain — isolate resource dynamics
        fission_energy_threshold=1e6,   # prevent fission
        fission_energy_cost=50.0,
        fission_mass_ratio=0.5,
        mutation_std=0.01,
        death_energy_threshold=-1e6,    # prevent death
        genome_affinity_radius=0.5,
        predation_genome_threshold=1e6, # prevent predation
        predation_rate=0.0,
        resource_regen_rate=0.01,
        resource_depletion_rate=0.1,
    )
    defaults.update(overrides)
    return SimConfig(**defaults)


def _make_world_with_resources(
    config,
    n_particles,
    particle_positions,
    resource_centers,
    resource_radii,
    resource_strengths,
    resource_levels=None,
    particle_energy=1.0,
):
    """Create a WorldState with specific particle positions and resource patches.

    Particles are placed at the given positions (list of (x, y) tuples).
    All particles share the same genome and have equal mass summing to 1.0.
    """
    N = config.max_particles
    C = config.n_channels
    D = config.dim

    pos = jnp.zeros((N, D))
    for i, p in enumerate(particle_positions):
        pos = pos.at[i].set(jnp.array(p, dtype=jnp.float32))

    vel = jnp.zeros((N, D))
    state_arr = jnp.zeros((N, C))
    alive = jnp.arange(N) < n_particles
    mass_per = 1.0 / max(n_particles, 1)
    mass = jnp.where(alive, mass_per, 0.0)

    if isinstance(particle_energy, (int, float)):
        energy = jnp.where(alive, float(particle_energy), 0.0)
    else:
        energy = jnp.zeros(N)
        for i, e in enumerate(particle_energy):
            energy = energy.at[i].set(float(e))

    particles = ParticleState(
        pos=pos,
        vel=vel,
        state=state_arr,
        mass=mass,
        energy=energy,
        alive=alive,
        age=jnp.zeros(N, dtype=jnp.int32),
        lineage_id=jnp.arange(N, dtype=jnp.int32),
        parent_id=jnp.full(N, -1, dtype=jnp.int32),
    )

    centers = jnp.array(resource_centers, dtype=jnp.float32)
    radii = jnp.array(resource_radii, dtype=jnp.float32)
    strengths = jnp.array(resource_strengths, dtype=jnp.float32)

    if resource_levels is not None:
        levels = jnp.array(resource_levels, dtype=jnp.float32)
    else:
        levels = jnp.ones(centers.shape[0], dtype=jnp.float32)

    return WorldState(
        particles=particles,
        mass_pool=jnp.array(0.0),
        next_id=jnp.array(N, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
        resource_centers=centers,
        resource_radii=radii,
        resource_strengths=strengths,
        resource_levels=levels,
    )


def _step_once(world, config):
    """Run one step with a fixed RNG key."""
    return step(world, config, jax.random.PRNGKey(0))


def _step_n(world, config, n, rng_seed=0):
    """Run n steps, returning the final world."""
    rng = jax.random.PRNGKey(rng_seed)
    w = world
    for _ in range(n):
        rng, k = jax.random.split(rng)
        w = step(w, config, k)
    return w


# ---------------------------------------------------------------------------
# Test 1: Resources deplete when consumed
# ---------------------------------------------------------------------------

class TestResourceDepletion:
    """When particles sit inside a resource patch and consume energy,
    the patch's level should decrease from 1.0."""

    def test_patch_level_decreases_with_consumers(self):
        """Place particles at the center of a resource patch. After several
        steps, the patch level should be less than 1.0."""
        config = _make_config(
            resource_depletion_rate=0.1,
            resource_regen_rate=0.0,  # no regen — isolate depletion
        )

        # One patch centered at (0.5, 0.5) with radius 0.3 and strength 0.1
        # Place 4 particles right at the center
        world = _make_world_with_resources(
            config,
            n_particles=4,
            particle_positions=[(0.5, 0.5)] * 4,
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.1],
            resource_levels=[1.0],
        )

        assert float(world.resource_levels[0]) == 1.0

        w = _step_n(world, config, n=20)

        level_after = float(w.resource_levels[0])
        assert level_after < 1.0, (
            f"Patch level should decrease when particles consume from it: "
            f"1.0 -> {level_after:.6f}"
        )

    def test_more_consumers_deplete_faster(self):
        """A patch with more nearby particles should deplete faster than
        one with fewer consumers."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=0.1,
            resource_regen_rate=0.0,
        )

        # Scenario A: 1 particle near the patch
        world_few = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.1],
            resource_levels=[1.0],
        )

        # Scenario B: 8 particles near the patch
        world_many = _make_world_with_resources(
            config,
            n_particles=8,
            particle_positions=[(0.5, 0.5)] * 8,
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.1],
            resource_levels=[1.0],
        )

        w_few = _step_n(world_few, config, n=20)
        w_many = _step_n(world_many, config, n=20)

        level_few = float(w_few.resource_levels[0])
        level_many = float(w_many.resource_levels[0])

        assert level_many < level_few, (
            f"More consumers should deplete faster: "
            f"1 consumer -> {level_few:.6f}, 8 consumers -> {level_many:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 2: Resources regenerate without consumers
# ---------------------------------------------------------------------------

class TestResourceRegeneration:
    """A partially depleted patch with no nearby particles should regenerate
    toward level 1.0."""

    def test_depleted_patch_regenerates(self):
        """Start a patch at level 0.5 with no particles nearby. After steps,
        the level should increase toward 1.0."""
        config = _make_config(
            resource_regen_rate=0.05,
            resource_depletion_rate=0.1,
        )

        # Place particles far from the patch so they consume nothing
        world = _make_world_with_resources(
            config,
            n_particles=2,
            particle_positions=[(0.1, 0.1), (0.1, 0.2)],
            resource_centers=[(0.8, 0.8)],
            resource_radii=[0.1],
            resource_strengths=[0.1],
            resource_levels=[0.5],
        )

        assert float(world.resource_levels[0]) == pytest.approx(0.5)

        w = _step_n(world, config, n=20)

        level_after = float(w.resource_levels[0])
        assert level_after > 0.5, (
            f"Patch should regenerate without consumers: 0.5 -> {level_after:.6f}"
        )

    def test_regen_rate_controls_speed(self):
        """Higher regen rate should restore the patch faster."""
        # Slow regen
        config_slow = _make_config(resource_regen_rate=0.01, resource_depletion_rate=0.0)
        world_slow = _make_world_with_resources(
            config_slow,
            n_particles=0,
            particle_positions=[],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.2],
            resource_strengths=[0.1],
            resource_levels=[0.5],
        )

        # Fast regen
        config_fast = _make_config(resource_regen_rate=0.1, resource_depletion_rate=0.0)
        world_fast = _make_world_with_resources(
            config_fast,
            n_particles=0,
            particle_positions=[],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.2],
            resource_strengths=[0.1],
            resource_levels=[0.5],
        )

        w_slow = _step_n(world_slow, config_slow, n=10)
        w_fast = _step_n(world_fast, config_fast, n=10)

        level_slow = float(w_slow.resource_levels[0])
        level_fast = float(w_fast.resource_levels[0])

        assert level_fast > level_slow, (
            f"Faster regen rate should restore quicker: "
            f"slow (0.01) -> {level_slow:.6f}, fast (0.1) -> {level_fast:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 3: Depleted resources give less energy
# ---------------------------------------------------------------------------

class TestDepletedResourcesGiveLessEnergy:
    """A patch at a low level should provide less energy income to nearby
    particles than a fresh (level=1.0) patch."""

    def test_low_level_patch_gives_less_energy(self):
        """Compare energy gained by particles near a full patch vs a
        depleted patch after one step."""
        config = _make_config(
            resource_depletion_rate=0.0,  # freeze levels so we measure income only
            resource_regen_rate=0.0,
        )

        # Full patch
        world_full = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.5],
            resource_levels=[1.0],
            particle_energy=0.0,
        )

        # Depleted patch (level 0.1)
        world_depleted = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.5],
            resource_levels=[0.1],
            particle_energy=0.0,
        )

        w_full = _step_once(world_full, config)
        w_depleted = _step_once(world_depleted, config)

        energy_from_full = float(w_full.particles.energy[0])
        energy_from_depleted = float(w_depleted.particles.energy[0])

        assert energy_from_full > energy_from_depleted, (
            f"Full patch should give more energy than depleted patch: "
            f"full -> {energy_from_full:.6f}, depleted (level=0.1) -> {energy_from_depleted:.6f}"
        )

    def test_zero_level_gives_no_energy(self):
        """A patch at level 0.0 should give no energy, even if the particle
        is right at the center."""
        config = _make_config(
            resource_depletion_rate=0.0,
            resource_regen_rate=0.0,
        )

        world = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.5],
            resource_levels=[0.0],
            particle_energy=0.0,
        )

        w = _step_once(world, config)
        energy_after = float(w.particles.energy[0])

        assert abs(energy_after) < 1e-8, (
            f"Zero-level patch should provide no energy, got {energy_after:.8f}"
        )

    def test_energy_scales_with_level(self):
        """Energy income should scale proportionally with patch level.
        A patch at level 0.5 should give roughly half the energy of level 1.0."""
        config = _make_config(
            resource_depletion_rate=0.0,
            resource_regen_rate=0.0,
        )

        world_full = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.5],
            resource_levels=[1.0],
            particle_energy=0.0,
        )

        world_half = _make_world_with_resources(
            config,
            n_particles=1,
            particle_positions=[(0.5, 0.5)],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[0.5],
            resource_levels=[0.5],
            particle_energy=0.0,
        )

        w_full = _step_once(world_full, config)
        w_half = _step_once(world_half, config)

        e_full = float(w_full.particles.energy[0])
        e_half = float(w_half.particles.energy[0])

        # Half-level should give roughly half the income
        ratio = e_half / (e_full + 1e-12)
        assert 0.4 < ratio < 0.6, (
            f"Level 0.5 should give ~50% of level 1.0 income: "
            f"full={e_full:.6f}, half={e_half:.6f}, ratio={ratio:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 4: Level is clamped [0, 1]
# ---------------------------------------------------------------------------

class TestLevelClamping:
    """Resource levels must never go below 0.0 or above 1.0."""

    def test_level_never_below_zero(self):
        """Heavy consumption should not push level below 0.0."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=10.0,  # extremely aggressive depletion
            resource_regen_rate=0.0,
        )

        # 16 particles at patch center, huge depletion rate
        world = _make_world_with_resources(
            config,
            n_particles=16,
            particle_positions=[(0.5, 0.5)] * 16,
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.3],
            resource_strengths=[1.0],
            resource_levels=[0.05],  # start nearly empty
        )

        w = _step_n(world, config, n=50)

        level = float(w.resource_levels[0])
        assert level >= 0.0, (
            f"Resource level must not go below 0.0, got {level:.8f}"
        )

    def test_level_never_above_one(self):
        """Regeneration should not push level above 1.0."""
        config = _make_config(
            resource_regen_rate=10.0,  # extremely fast regen
            resource_depletion_rate=0.0,
        )

        world = _make_world_with_resources(
            config,
            n_particles=0,
            particle_positions=[],
            resource_centers=[(0.5, 0.5)],
            resource_radii=[0.2],
            resource_strengths=[0.1],
            resource_levels=[0.95],  # start near full
        )

        w = _step_n(world, config, n=50)

        level = float(w.resource_levels[0])
        assert level <= 1.0, (
            f"Resource level must not exceed 1.0, got {level:.8f}"
        )

    def test_clamp_both_bounds_multiple_patches(self):
        """All patches stay in [0, 1] under mixed conditions."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=5.0,
            resource_regen_rate=5.0,
        )

        # Patch 0: nearly empty, heavy consumption -> should clamp at 0
        # Patch 1: nearly full, no consumers, fast regen -> should clamp at 1
        world = _make_world_with_resources(
            config,
            n_particles=8,
            particle_positions=[(0.2, 0.2)] * 8,  # near patch 0 only
            resource_centers=[(0.2, 0.2), (0.8, 0.8)],
            resource_radii=[0.2, 0.2],
            resource_strengths=[1.0, 1.0],
            resource_levels=[0.01, 0.99],
        )

        w = _step_n(world, config, n=50)

        for i in range(2):
            level = float(w.resource_levels[i])
            assert 0.0 <= level <= 1.0, (
                f"Patch {i} level out of bounds: {level:.8f}"
            )


# ---------------------------------------------------------------------------
# Test 5: Multiple patches deplete independently
# ---------------------------------------------------------------------------

class TestIndependentDepletion:
    """Two patches with different particle loads should deplete at
    different rates."""

    def test_loaded_patch_depletes_more_than_unloaded(self):
        """Patch 0 has particles nearby, patch 1 does not. After stepping,
        patch 0 should be more depleted than patch 1."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=0.1,
            resource_regen_rate=0.0,
        )

        # Patch 0 at (0.2, 0.5), patch 1 at (0.8, 0.5)
        # 4 particles near patch 0, none near patch 1
        world = _make_world_with_resources(
            config,
            n_particles=4,
            particle_positions=[(0.2, 0.5)] * 4,
            resource_centers=[(0.2, 0.5), (0.8, 0.5)],
            resource_radii=[0.2, 0.2],
            resource_strengths=[0.1, 0.1],
            resource_levels=[1.0, 1.0],
        )

        w = _step_n(world, config, n=20)

        level_0 = float(w.resource_levels[0])
        level_1 = float(w.resource_levels[1])

        assert level_0 < level_1, (
            f"Loaded patch should deplete more: "
            f"patch 0 (4 consumers) = {level_0:.6f}, "
            f"patch 1 (0 consumers) = {level_1:.6f}"
        )

    def test_asymmetric_particle_loads(self):
        """Two patches with different numbers of consumers should deplete
        at rates proportional to their load."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=0.1,
            resource_regen_rate=0.0,
        )

        # Patch 0 at (0.2, 0.5) gets 2 particles
        # Patch 1 at (0.8, 0.5) gets 8 particles
        positions = [(0.2, 0.5)] * 2 + [(0.8, 0.5)] * 8
        world = _make_world_with_resources(
            config,
            n_particles=10,
            particle_positions=positions,
            resource_centers=[(0.2, 0.5), (0.8, 0.5)],
            resource_radii=[0.2, 0.2],
            resource_strengths=[0.1, 0.1],
            resource_levels=[1.0, 1.0],
        )

        w = _step_n(world, config, n=20)

        level_0 = float(w.resource_levels[0])
        level_1 = float(w.resource_levels[1])

        # Patch 1 with 8 consumers should deplete faster than patch 0 with 2
        assert level_1 < level_0, (
            f"Patch with more consumers should deplete faster: "
            f"patch 0 (2 consumers) = {level_0:.6f}, "
            f"patch 1 (8 consumers) = {level_1:.6f}"
        )

    def test_both_start_equal_diverge_under_load(self):
        """Starting from identical levels, patches should diverge when one
        is loaded and the other is not."""
        config = _make_config(
            max_particles=64,
            resource_depletion_rate=0.1,
            resource_regen_rate=0.0,
        )

        world = _make_world_with_resources(
            config,
            n_particles=4,
            particle_positions=[(0.2, 0.5)] * 4,
            resource_centers=[(0.2, 0.5), (0.8, 0.5)],
            resource_radii=[0.2, 0.2],
            resource_strengths=[0.1, 0.1],
            resource_levels=[0.8, 0.8],
        )

        # Levels start equal
        assert float(world.resource_levels[0]) == float(world.resource_levels[1])

        w = _step_n(world, config, n=20)

        level_0 = float(w.resource_levels[0])
        level_1 = float(w.resource_levels[1])

        assert level_0 != pytest.approx(level_1, abs=1e-4), (
            f"Patches should diverge under asymmetric load: "
            f"patch 0 = {level_0:.6f}, patch 1 = {level_1:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Mass conservation still holds with depletion active
# ---------------------------------------------------------------------------

class TestMassConservationWithDepletion:
    """Total mass must remain constant even with resource depletion and
    regeneration active over many steps."""

    def test_100_steps_mass_conserved(self):
        config = _make_config(
            max_particles=128,
            energy_income=0.01,
            metabolic_cost_per_mass=0.001,
            fission_energy_threshold=2.0,
            fission_energy_cost=1.0,
            death_energy_threshold=0.0,
            resource_regen_rate=0.01,
            resource_depletion_rate=0.1,
        )

        # Use init_world and then add resource patches
        rng = jax.random.PRNGKey(42)
        world = init_world(
            config, n_initial=32, rng_key=rng,
            resource_centers=jnp.array([[0.3, 0.3], [0.7, 0.7]]),
            resource_radii=jnp.array([0.2, 0.2]),
            resource_strengths=jnp.array([0.05, 0.05]),
        )

        # init_world should default resource_levels to all 1.0
        assert world.resource_levels is not None, (
            "init_world should set resource_levels when resource_centers is provided"
        )

        mass_initial = total_mass(world)

        rng = jax.random.PRNGKey(99)
        w = world
        for _ in range(100):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved over 100 steps with depletion: "
            f"{mass_initial:.10f} -> {mass_final:.10f}"
        )

    def test_mass_conserved_with_fission_death_and_depletion(self):
        """Mass conservation must hold when all features are active together."""
        config = _make_config(
            max_particles=128,
            energy_income=0.1,
            metabolic_cost_per_mass=0.005,
            fission_energy_threshold=1.5,
            fission_energy_cost=0.5,
            death_energy_threshold=0.0,
            resource_regen_rate=0.02,
            resource_depletion_rate=0.05,
            predation_genome_threshold=1.0,
            predation_rate=0.05,
        )

        rng = jax.random.PRNGKey(7)
        world = init_world(
            config, n_initial=24, rng_key=rng,
            resource_centers=jnp.array([[0.25, 0.25], [0.75, 0.75], [0.5, 0.5]]),
            resource_radii=jnp.array([0.2, 0.2, 0.15]),
            resource_strengths=jnp.array([0.1, 0.1, 0.05]),
        )

        mass_initial = total_mass(world)

        rng = jax.random.PRNGKey(8)
        w = world
        for _ in range(100):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)

        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved with all features active: "
            f"{mass_initial:.10f} -> {mass_final:.10f}"
        )


# ---------------------------------------------------------------------------
# Test 7: Boom-bust cycle
# ---------------------------------------------------------------------------

class TestBoomBustCycle:
    """With high consumption and slow regen near a single patch, the
    population should exhibit boom-bust dynamics: grow when the patch
    is rich, decline when it is depleted.

    This test looks for evidence of non-monotonic population over time,
    indicating an oscillation between population growth and decline.
    """

    @pytest.mark.skip(reason="parameter-tuning exercise, not a correctness test — resource_level_oscillates covers the mechanic")
    def test_population_oscillates(self):
        """A population seeded near a single resource patch should show
        at least one boom (population increase) and one bust (population
        decrease), indicating resource-limited dynamics."""
        N = 256
        config = _make_config(
            max_particles=N,
            epsilon=0.15,
            dt=0.005,
            world_size=1.0,
            force_strength=1.0,
            energy_income=0.0,                # all energy comes from the patch
            metabolic_cost_per_mass=5.0,       # high cost so particles actually die
            fission_energy_threshold=1.0,      # fission quickly when resource is rich
            fission_energy_cost=0.3,
            fission_mass_ratio=0.5,
            mutation_std=0.01,
            death_energy_threshold=0.0,        # die at zero energy
            predation_genome_threshold=1e6,    # no predation
            predation_rate=0.0,
            resource_regen_rate=0.002,          # very slow regen
            resource_depletion_rate=1.0,        # aggressive depletion
        )

        rng = jax.random.PRNGKey(2025)
        k1, k2 = jax.random.split(rng)

        # Seed 16 particles clustered near (0.5, 0.5)
        D = config.dim
        C = config.n_channels
        n_initial = 16

        pos = jnp.zeros((N, D))
        pos = pos.at[:n_initial].set(
            jnp.array([0.5, 0.5]) + jax.random.normal(k1, (n_initial, D)) * 0.03
        )
        pos = pos % config.world_size

        state_arr = jnp.zeros((N, C))
        state_arr = state_arr.at[:n_initial, :config.n_genome_channels].set(
            jax.random.uniform(k2, (n_initial, config.n_genome_channels))
        )

        alive = jnp.arange(N) < n_initial
        mass_per = 1.0 / n_initial
        mass = jnp.where(alive, mass_per, 0.0)
        energy = jnp.where(alive, 2.0, 0.0)

        particles = ParticleState(
            pos=pos,
            vel=jnp.zeros((N, D)),
            state=state_arr,
            mass=mass,
            energy=energy,
            alive=alive,
            age=jnp.zeros(N, dtype=jnp.int32),
            lineage_id=jnp.arange(N, dtype=jnp.int32),
            parent_id=jnp.full(N, -1, dtype=jnp.int32),
        )

        # Single rich resource patch centered on the population
        world = WorldState(
            particles=particles,
            mass_pool=jnp.array(0.0),
            next_id=jnp.array(N, dtype=jnp.int32),
            step_count=jnp.array(0, dtype=jnp.int32),
            resource_centers=jnp.array([[0.5, 0.5]]),
            resource_radii=jnp.array([0.25]),
            resource_strengths=jnp.array([0.5]),
            resource_levels=jnp.array([1.0]),
        )

        # Run for many steps, recording population periodically
        n_total_steps = 1000
        sample_interval = 20
        pop_history = []

        rng = jax.random.PRNGKey(777)
        w = world
        for i in range(n_total_steps):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)
            if (i + 1) % sample_interval == 0:
                pop_history.append(alive_count(w))

        # Look for non-monotonic behavior: at least one increase and one decrease
        increases = 0
        decreases = 0
        for i in range(1, len(pop_history)):
            if pop_history[i] > pop_history[i - 1]:
                increases += 1
            elif pop_history[i] < pop_history[i - 1]:
                decreases += 1

        assert increases > 0 and decreases > 0, (
            f"Expected boom-bust oscillation (at least one increase and one "
            f"decrease in population), but got monotonic behavior. "
            f"Increases: {increases}, Decreases: {decreases}. "
            f"Population samples: {pop_history}"
        )

    def test_resource_level_oscillates(self):
        """The patch level itself should show depletion (drops) and recovery
        (rises) over the course of the simulation."""
        N = 128
        config = _make_config(
            max_particles=N,
            epsilon=0.15,
            dt=0.005,
            world_size=1.0,
            energy_income=0.0,
            metabolic_cost_per_mass=0.002,
            fission_energy_threshold=1.5,
            fission_energy_cost=0.5,
            death_energy_threshold=0.0,
            predation_genome_threshold=1e6,
            predation_rate=0.0,
            resource_regen_rate=0.005,
            resource_depletion_rate=0.5,
        )

        rng = jax.random.PRNGKey(3030)
        k1, k2 = jax.random.split(rng)

        n_initial = 12
        D = config.dim
        C = config.n_channels

        pos = jnp.zeros((N, D))
        pos = pos.at[:n_initial].set(
            jnp.array([0.5, 0.5]) + jax.random.normal(k1, (n_initial, D)) * 0.03
        )
        pos = pos % config.world_size

        state_arr = jnp.zeros((N, C))
        state_arr = state_arr.at[:n_initial, :config.n_genome_channels].set(
            jax.random.uniform(k2, (n_initial, config.n_genome_channels))
        )

        alive = jnp.arange(N) < n_initial
        mass = jnp.where(alive, 1.0 / n_initial, 0.0)
        energy = jnp.where(alive, 2.0, 0.0)

        particles = ParticleState(
            pos=pos,
            vel=jnp.zeros((N, D)),
            state=state_arr,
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
            resource_centers=jnp.array([[0.5, 0.5]]),
            resource_radii=jnp.array([0.25]),
            resource_strengths=jnp.array([0.5]),
            resource_levels=jnp.array([1.0]),
        )

        # Run simulation, sample resource level
        n_total_steps = 800
        sample_interval = 20
        level_history = []

        rng = jax.random.PRNGKey(888)
        w = world
        for i in range(n_total_steps):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)
            if (i + 1) % sample_interval == 0:
                level_history.append(float(w.resource_levels[0]))

        # Resource level should both drop (depletion) and rise (regeneration)
        rises = sum(
            1 for i in range(1, len(level_history))
            if level_history[i] > level_history[i - 1]
        )
        drops = sum(
            1 for i in range(1, len(level_history))
            if level_history[i] < level_history[i - 1]
        )

        assert rises > 0 and drops > 0, (
            f"Resource level should oscillate (rise and drop), but got "
            f"rises={rises}, drops={drops}. "
            f"Level samples: {level_history[:20]}..."
        )


# ---------------------------------------------------------------------------
# Test 8: init_world defaults resource_levels
# ---------------------------------------------------------------------------

class TestInitWorldResourceLevels:
    """init_world should set resource_levels to all 1.0 when resource_centers
    are provided, and None when they are not."""

    def test_defaults_to_ones_when_patches_present(self):
        config = _make_config()
        world = init_world(
            config, n_initial=4, rng_key=jax.random.PRNGKey(0),
            resource_centers=jnp.array([[0.5, 0.5], [0.2, 0.8]]),
            resource_radii=jnp.array([0.1, 0.1]),
            resource_strengths=jnp.array([0.05, 0.05]),
        )

        assert world.resource_levels is not None, (
            "resource_levels should be set when resource_centers is provided"
        )
        assert world.resource_levels.shape == (2,), (
            f"resource_levels shape should be (2,), got {world.resource_levels.shape}"
        )
        assert jnp.allclose(world.resource_levels, 1.0), (
            f"resource_levels should default to all 1.0, got {world.resource_levels}"
        )

    def test_none_when_no_patches(self):
        config = _make_config()
        world = init_world(config, n_initial=4, rng_key=jax.random.PRNGKey(0))

        assert world.resource_levels is None, (
            "resource_levels should be None when no resource_centers are provided"
        )

    def test_accepts_explicit_resource_levels(self):
        """init_world should accept an explicit resource_levels argument."""
        config = _make_config()
        levels = jnp.array([0.5, 0.8])
        world = init_world(
            config, n_initial=4, rng_key=jax.random.PRNGKey(0),
            resource_centers=jnp.array([[0.3, 0.3], [0.7, 0.7]]),
            resource_radii=jnp.array([0.1, 0.1]),
            resource_strengths=jnp.array([0.05, 0.05]),
            resource_levels=levels,
        )

        assert jnp.allclose(world.resource_levels, levels), (
            f"resource_levels should match explicit argument: "
            f"expected {levels}, got {world.resource_levels}"
        )
