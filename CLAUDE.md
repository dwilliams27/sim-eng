# sim-eng

Multi-engine simulation playground for emergent systems.

## Philosophy

Each engine is sovereign — no shared base classes, no forced interfaces.
Engines can use any framework, any architecture. Shared code under `shared/` is opt-in.

## Structure

- `engines/<name>/` — self-contained simulation engines
- `shared/` — opt-in cross-engine utilities (viz, checkpointing, metrics)
- `runs/` — run outputs (gitignored)
- `notebooks/` — exploration and analysis
- `scripts/` — entry points and tooling

## Current engines

### particle_lenia (`engines/particle_lenia/`)

Darwinian particle simulation with SPH-based perception.
Based on Neural Particle Automata (Kim et al. 2026, arXiv:2601.16096).

Phase progression:
1. Hand-designed force rule + mass-conserving Darwinian lifecycle + tier 1/2 tests (**current**)
2. Neural MLP rule swap (NPA-style shared adaptation network)
3. Search loop (CMA-ES via evosax / ASAL-style FM scoring)

Key invariant: `sum(mass * alive) + mass_pool = constant` (to FP epsilon, every step)

## Test tiers

Engines use a 4-tier test hierarchy. Tier 1 is the hard floor — code that fails tier 1 is broken.

- **Tier 1** — Per-step physical invariants: mass conservation, bit-exact reproducibility, no spontaneous creation
- **Tier 2** — Reference trajectories: known stable patterns remain stable within tolerance
- **Tier 3** — Statistical equilibrium: Boltzmann tails, detailed balance under symmetric ICs
- **Tier 4** — Behavioral: clustering signatures, lineage tracking, food-web detectability

Run all tests: `uv run pytest`
Run one engine's tests: `uv run pytest engines/particle_lenia/`

## Supply chain policy

`exclude-newer` in pyproject.toml prevents installing packages published less than 7 days ago.
Before running `uv lock`, update the date to 7 days before today.

## Compute

- Local: M2 Pro 16GB — JAX CPU (or Metal via jax-metal plugin)
- Cloud: spot A10G instances, ~$50 total budget
- Current O(N²) pairwise SPH limits to ~5k particles; spatial hashing needed for 50k+
