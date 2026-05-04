"""Tier 1 tests: per-step physical invariants.

These must pass unconditionally. They are the hard floor that makes
faking the physics infeasible.

Invariants tested:
- Total mass (alive particles + pool) conserved to FP epsilon every step
- Bit-exact reproducibility under fixed seed
- No spontaneous particle creation from empty state
"""

import jax
import jax.numpy as jnp
import pytest

from engines.particle_lenia.config import SimConfig
from engines.particle_lenia.state import init_world, WorldState
from engines.particle_lenia.step import step


def total_mass(world: WorldState) -> float:
    """Total system mass: alive particle mass + mass pool."""
    p = world.particles
    return float(jnp.sum(p.mass * p.alive) + world.mass_pool)


def alive_count(world: WorldState) -> int:
    return int(jnp.sum(world.particles.alive))


@pytest.fixture
def config():
    return SimConfig(
        max_particles=256,
        n_channels=16,
        n_genome_channels=8,
        epsilon=0.1,
        dt=0.01,
        world_size=1.0,
        energy_income=0.005,
        metabolic_cost_per_mass=0.001,
        fission_energy_threshold=2.0,
        fission_energy_cost=1.0,
        fission_mass_ratio=0.5,
        mutation_std=0.01,
        death_energy_threshold=0.0,
    )


@pytest.fixture
def world(config):
    return init_world(config, n_initial=64, rng_key=jax.random.PRNGKey(42))


class TestMassConservation:
    """Total system mass must be conserved to floating-point epsilon."""

    def test_single_step(self, world, config):
        mass_before = total_mass(world)
        w = step(world, config, jax.random.PRNGKey(0))
        mass_after = total_mass(w)
        assert abs(mass_after - mass_before) < 1e-5, (
            f"Mass not conserved: {mass_before:.10f} -> {mass_after:.10f}"
        )

    def test_100_steps(self, world, config):
        mass_initial = total_mass(world)
        rng = jax.random.PRNGKey(1)
        w = world
        for _ in range(100):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)
        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass drifted over 100 steps: {mass_initial:.10f} -> {mass_final:.10f}"
        )

    def test_mass_conserved_through_fission(self, config):
        """Force fission to happen and verify mass is still conserved."""
        cfg = config._replace(
            fission_energy_threshold=0.5,
            energy_income=0.5,  # high income -> quick fission
        )
        w = init_world(cfg, n_initial=16, rng_key=jax.random.PRNGKey(10))
        mass_initial = total_mass(w)

        rng = jax.random.PRNGKey(20)
        for _ in range(50):
            rng, k = jax.random.split(rng)
            w = step(w, cfg, k)

        # Fission should have happened (more alive than started)
        assert alive_count(w) > 16, "No fission occurred — test is vacuous"
        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved through fission: {mass_initial:.10f} -> {mass_final:.10f}"
        )

    def test_mass_conserved_through_death(self, config):
        """Force death and verify mass (alive + pool) is conserved."""
        cfg = config._replace(
            energy_income=0.0,  # no income -> energy drains -> death
            metabolic_cost_per_mass=10.0,  # fast drain (energy ~= 1 - 10*mass*steps)
        )
        w = init_world(cfg, n_initial=32, rng_key=jax.random.PRNGKey(30))
        mass_initial = total_mass(w)

        rng = jax.random.PRNGKey(40)
        for _ in range(50):
            rng, k = jax.random.split(rng)
            w = step(w, cfg, k)

        assert alive_count(w) < 32, "No deaths occurred — test is vacuous"
        mass_final = total_mass(w)
        assert abs(mass_final - mass_initial) < 1e-4, (
            f"Mass not conserved through death: {mass_initial:.10f} -> {mass_final:.10f}"
        )


class TestReproducibility:
    """Bit-exact reproducibility under fixed seed."""

    def test_deterministic_same_seed(self, world, config):
        w1 = step(world, config, jax.random.PRNGKey(42))
        w2 = step(world, config, jax.random.PRNGKey(42))
        assert jnp.allclose(w1.particles.pos, w2.particles.pos)
        assert jnp.allclose(w1.particles.vel, w2.particles.vel)
        assert jnp.allclose(w1.particles.energy, w2.particles.energy)
        assert jnp.allclose(w1.particles.mass, w2.particles.mass)


class TestNoSpontaneousCreation:
    """Particles cannot appear from nothing."""

    def test_empty_world_stays_empty(self, config):
        w = init_world(config, n_initial=0, rng_key=jax.random.PRNGKey(55))
        rng = jax.random.PRNGKey(3)
        for _ in range(20):
            rng, k = jax.random.split(rng)
            w = step(w, config, k)
        assert alive_count(w) == 0, "Particles appeared from nothing"
        assert total_mass(w) == 0.0, "Mass appeared from nothing"

    def test_no_mass_from_nothing(self, config):
        w = init_world(config, n_initial=0, rng_key=jax.random.PRNGKey(66))
        assert total_mass(w) == 0.0
        w = step(w, config, jax.random.PRNGKey(77))
        assert total_mass(w) == 0.0
