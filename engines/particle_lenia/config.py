"""Simulation configuration for the Particle Lenia engine."""

from typing import NamedTuple


class SimConfig(NamedTuple):
    """All parameters for a simulation run. Immutable."""

    # System size
    max_particles: int = 4096
    dim: int = 2

    # State channels: first n_genome_channels are heritable during fission
    n_channels: int = 16
    n_genome_channels: int = 8

    # SPH
    epsilon: float = 0.1  # support radius

    # Integration
    dt: float = 0.01

    # World
    world_size: float = 1.0  # periodic box side length

    # Forces
    force_strength: float = 1.0

    # Energy / metabolism
    energy_income: float = 0.005  # energy per alive particle per step
    metabolic_cost_per_mass: float = 0.001  # energy cost per unit mass per step

    # Replication
    fission_energy_threshold: float = 2.0
    fission_energy_cost: float = 1.0  # deducted from parent on fission
    fission_mass_ratio: float = 0.5  # fraction of parent mass given to child
    mutation_std: float = 0.01  # Gaussian noise on genome during fission

    # Death
    death_energy_threshold: float = 0.0  # die when energy <= this

    # Genome interactions
    genome_affinity_radius: float = 0.5  # genome L2 distance crossover: attract below, repel above

    # Predation
    predation_genome_threshold: float = 1.0  # min genome L2 distance for predation
    predation_rate: float = 0.1  # energy transfer rate per step

    # Resource depletion / regeneration
    resource_regen_rate: float = 0.01  # level recovery per step toward 1.0
    resource_depletion_rate: float = 0.1  # level drop per unit energy consumed
