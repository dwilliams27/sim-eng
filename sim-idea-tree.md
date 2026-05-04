# Cell-Fight-Adjacent Sim: Idea Tree & Decisions

Working doc capturing where we are. Structured so we can branch back to upstream nodes if the current narrowing turns out to be wrong.

## North Star

Emergent simulation, test-driven so coding agents are forced to build the actual system (correct invariants make faking infeasible). Leave running ~3 days, find genuinely surprising structures. Surprise priority: **structural** (food webs, replicators, signaling, lineages) > **visual** > **computational/informational**.

Inspiration: Jamie Simon's cell-fight post (cellular Potts model with hitpoint mechanic). Adjacent territory, not literal extension.

## Framing Principle

Test-driven agent dev pushes substrate choice. Substrates with free invariants from physics/math are the lowest-friction targets:

- Mass / energy / momentum conservation
- Detailed balance
- Stoichiometry / atom counts
- Reversibility
- Known critical exponents at phase transitions
- Reference trajectories that should reproduce within tolerance

Design move: **lock the physics layer with brutal tests; let the life-like layer emerge loosely on top.** Agent has to get physics right or everything collapses.

Counter-tension: continuous-field substrates are visually rich but structurally *opaque*. To get the structural surprise we want, the substrate should make **identity, lineage, and resource flow first-class observables** — not things to reconstruct from cluster analysis afterward.

## Original Direction Tree (full set, for branching back)

Five branches surfaced initially. Current focus is on 2 and 5; the others are not rejected, just not the current path.

1. **Cellular Potts++ for tissue/morphogenesis** — Simon's substrate but biological. Differential adhesion, chemotaxis, division/death, internal cell state. CPM literature gives published targets (Steinberg's hypothesis, branching morphogenesis, tumor spheroid curvature) usable as tests. *Not current focus.*

2. **Flow-Lenia with multispecies parameter localization** — mass-conservative continuous CA with parameters embedded in the field, enabling proto-evolution between coexisting species. Plantec et al, 2022/2025. **Picked.**

3. **Artificial chemistry with autocatalysis** — symbolic strings reacting under conservation laws. Fontana's AlChemy, Kauffman NK, Squirm3. Less visual; structurally rich (autocatalytic networks, hypercycles, proto-metabolisms). Best fit if user later upweights structural/computational surprise over visual. *Not current focus.*

4. **Active matter with internal state** — self-propelled particles, internal chemistry, polarity. Vicsek-extended models. Flocking, vortex, jamming, proto-tissues. Physics literature has predicted phase diagrams as test targets. *Not current focus.*

5. **Neural CA on physics-conserving substrate** — neural local rule wrapped in mass-conserving reintegration step. ASAL-style FM-scored interestingness as outer search loop. **Picked.**

## User's Stated Priorities

- Surprise rank: structural > visual > computational
- Compute: M2 Pro 16GB local; cloud OK if total cost < ~$50
- Continuous fields vs discrete particles vs symbolic chemistry: not committed; both doors open
- Strong interest in using the 2026 Neural Particle Automata paper as a base

## Three Concrete Project Shapes (narrowed from picks)

All share the same spine: invariant-conserving substrate + parameter localization + designed for legible identity. Differ in what carries identity.

### A. Flow-Lenia + parameter localization + resource fields

Closest to direction #2. Continuous fields, mass-conserving reintegration.

- Multiple channels: matter, resource fields, parameter field
- Each "creature" has a genome (parameter vector) flowing with its mass
- Lineage by clustering parameter field over time
- Predator-prey emerges if one species' mass is another's resource

### B. Particle Lenia + per-particle genome + resource interactions

Toward direction #5, more discrete-flavored.

- Particles instead of fields; identity is intrinsic
- Each particle: position, internal state, parameter genome
- Mass conservation = particle count; momentum testable
- Visually less rich than fields, structurally maximally legible
- M2-friendly at moderate N (~5–50k particles)

### C. Neural-rule wrapped in conserving substrate

Full #5.

- A or B but local update = small MLP outputting velocity/force, not mass
- Conservation wrapper still gives invariants for free
- **Neural Particle Automata (Kim et al, KAIST/EPFL, Jan 2026, arXiv:2601.16096)** is essentially this for particles
- Search via gradient descent (differentiable rollout) / evolution strategies / ASAL-style FM scoring
- Risk: less interpretable behavior signatures than parameter signatures
- Mitigation: cluster on behavior trajectories rather than on parameters

## Current Recommendation

Start with **B**, swap in C's neural rule once harness/tests/analysis pipeline are running. Given user's expressed interest in the 2026 NPA paper, C likely arrives early — possibly the project is "B as scaffolding, C as target."

## Compute Reality Check

M2 Pro 16GB with JAX-Metal or PyTorch-MPS:

- Particles: ~50k at hundreds of steps/sec (comfortable)
- Field grids: 256² × 4–8 channels (marginal for long runs)

3-day runs:

- Local-only path: feasible for particles, tight for fields
- $50 cloud budget ≈ 50–70 A10G hours at spot pricing
- Better pattern: develop locally, do long runs on spot in 12–24h chunks with checkpointing
- Particles win on local-only; fields win on visual richness

## Test-Tier Structure

To force agents to build correctly rather than fake their way through:

- **Tier 1 — per-step physical invariants** (hard floor). Mass/particle-count to floating-point ε every step, energy bounds, bit-exact reproducibility under fixed seed, no spontaneous matter creation under no-source conditions. Almost impossible to fake.
- **Tier 2 — reference trajectories.** Known stable patterns (Lenia orbium, simple particle clusters) remain stable within tolerance for many steps.
- **Tier 3 — statistical equilibrium.** Boltzmann-shaped tails over long windows, detailed balance under symmetric initial conditions.
- **Tier 4 — behavioral.** Clustering signatures, lineage tracking, food-web detectability.

Tiers 1–2 are the dev forcing function. Tiers 3–4 decide whether the long run is interesting.

## Open Questions / Branch Points

1. **Darwinian vs autopoietic framing?** Major design fork.
   - *Darwinian*: replication + mutation + selection baked in. Lineage trees, speciation, arms races. Higher engineering load. Replication breaks strict mass conservation — must define what's preserved across a split (parameters? mass? energy?).
   - *Autopoietic*: persistent self-organizing structures without replication-with-variation. Cleaner invariants, lower engineering cost, surprising in a different way (oscillators meeting gliders, transient interactions).
2. **Substrate choice still open**: B vs C, particles vs hybrid.
3. **Search loop for neural rule**: gradient descent (needs differentiable rollout), evolution strategies (CMA-ES, evosax), or ASAL-style FM scoring of long rollouts. Very different cost profiles.
4. **Replication mechanism (if darwinian)**: how do particles/patches split? What's preserved? What mutates? Mass-conserving split is one option; alternatively, growth-then-fission with energy cost.
5. **Fitness pressure (if darwinian)**: resource scarcity is the natural one. Alternatives include metabolic cost, predation, environmental cycling.

## Reference Papers / Resources (verified)

- **Flow-Lenia** — Plantec et al. arXiv:2212.07906 (orig 2022, ALIFE 2023) and arXiv:2506.08569 (2025 extension with multispecies and evolutionary activity).
- **ASAL — Automated Search for Artificial Life** — Kumar, Lu, Kirsch, Tang, Stanley, Isola, Ha. arXiv:2412.17799 (Dec 2024). Code: github.com/SakanaAI/asal. Vision-language FM scoring across Boids, Particle Life, GoL, Lenia, NCA.
- **Neural Particle Automata** — Kim, Pajouheshgar, Süsstrunk. arXiv:2601.16096 (Jan 2026). Lagrangian generalization of NCA to particle systems. Primary candidate base for direction C.
- **Particle Lenia** — Mordvintsev, Niklasson, Randazzo (2022). google-research.github.io/self-organising-systems/particle-lenia/. Hand-designed predecessor to NPA.
- **Lenia** — Chan (2018+). Wikipedia has overview; Chan's original papers are the canonical references.
- **Cellular Potts model** — Wikipedia entry; Graner & Glazier original papers; Simon's blog post for the gladiator-cell extension.
- **Cell-fight post (origin)** — jamiesimon.io/blog/cell-fight/. Code: github.com/james-simon/cell-fight.

## Things Yet To Pull / Investigate

- Evolutionary activity metrics (Bedau-style) for measuring open-endedness during long runs
- Falk et al, "Curiosity-driven search for novel non-equilibrium behaviors", Phys Rev Research 6:033052 (2024)
- Mesh NCA / NoiseNCA (Pajouheshgar et al) for irregular-domain extensions
- Faldor & Cully, "Toward artificial open-ended evolution within Lenia using quality-diversity"
- evosax (JAX evolution strategies library) for the search loop in C

---

*Last updated: conversation state as of initial scoping. Update as branches close or open.*
