"""Particle Lenia engine — Darwinian particle simulation with SPH perception.

Phase 1: Hand-designed force rule with mass-conserving Darwinian lifecycle.
Phase 2: Neural rule swap (NPA-style MLP).
Phase 3: Search loop for interesting behaviors.
"""

from .config import SimConfig
from .state import ParticleState, WorldState, init_world
from .step import step
