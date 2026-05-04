"""Real-time visualization of the Darwinian particle simulation.

Controls:
    Space    — pause / resume
    Up/Down  — increase / decrease steps per frame
    R        — reset simulation (new random seed)
    Escape   — quit
"""

import numpy as np
import matplotlib.colors as mcolors
import pygame

WINDOW = 800
STATS_H = 36
BG = (8, 8, 12)
TARGET_FPS = 60


def _particle_colors(genome, energy, alive):
    """Vectorized genome -> RGB via HSV. Energy modulates brightness."""
    n = genome.shape[0]
    hue = genome[:, 0] % 1.0
    sat = np.clip(0.5 + 0.5 * np.tanh(genome[:, 1]), 0.4, 1.0)
    val = np.clip(0.25 + 0.75 * np.minimum(energy / 2.0, 1.0), 0.1, 1.0)
    val = np.where(alive, val, 0.0)

    hsv = np.stack([hue, sat, val], axis=-1)  # (N, 3)
    rgb = mcolors.hsv_to_rgb(hsv)             # (N, 3) float [0,1]
    return (rgb * 255).astype(np.uint8)


def _render(screen, font, world, config, spf, fps):
    screen.fill(BG)
    scale = WINDOW / config.world_size

    p = world.particles
    pos = np.asarray(p.pos)
    alive = np.asarray(p.alive).astype(bool)
    genome = np.asarray(p.state[:, :3])
    energy = np.asarray(p.energy)
    mass = np.asarray(p.mass)

    # Resource patches — translucent green circles
    if world.resource_centers is not None:
        centers = np.asarray(world.resource_centers)
        radii = np.asarray(world.resource_radii)
        strengths = np.asarray(world.resource_strengths)
        for i in range(len(centers)):
            cx = int(centers[i, 0] * scale)
            cy = int(centers[i, 1] * scale)
            r = max(1, int(radii[i] * scale))
            alpha = int(np.clip(strengths[i] * 600, 15, 70))
            surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            pygame.draw.circle(surf, (40, 200, 80, alpha), (r, r), r)
            screen.blit(surf, (cx - r, cy - r))

    # Particles
    colors = _particle_colors(genome, energy, alive)
    alive_idx = np.where(alive)[0]
    for i in alive_idx:
        x = int(pos[i, 0] * scale) % WINDOW
        y = int(pos[i, 1] * scale) % WINDOW
        r = max(2, int(np.sqrt(mass[i] * 8000) + 0.5))
        pygame.draw.circle(screen, tuple(colors[i]), (x, y), r)

    # Stats
    n_alive = len(alive_idx)
    t_mass = float(np.sum(mass[alive]) + float(world.mass_pool))
    step_n = int(world.step_count)
    txt = f"alive:{n_alive:>5}   mass:{t_mass:.4f}   step:{step_n:>6}   spf:{spf}   fps:{fps:>4.0f}"
    text_surf = font.render(txt, True, (160, 160, 170))
    screen.blit(text_surf, (10, WINDOW + 6))


def main():
    import jax
    import jax.numpy as jnp
    from .config import SimConfig
    from .state import init_world
    from .step import step

    pygame.init()
    screen = pygame.display.set_mode((WINDOW, WINDOW + STATS_H))
    pygame.display.set_caption("Particle Lenia")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 15)

    config = SimConfig(
        max_particles=1024,
        n_channels=16,
        n_genome_channels=8,
        epsilon=0.08,
        dt=0.005,
        world_size=1.0,
        force_strength=2.0,
        energy_income=0.001,
        metabolic_cost_per_mass=0.3,
        fission_energy_threshold=1.5,
        fission_energy_cost=1.0,
        fission_mass_ratio=0.5,
        mutation_std=0.05,
        death_energy_threshold=0.0,
    )

    resource_centers = jnp.array([
        [0.20, 0.30], [0.70, 0.20], [0.50, 0.70],
        [0.15, 0.80], [0.85, 0.65],
    ])
    resource_radii = jnp.array([0.15, 0.18, 0.20, 0.12, 0.14])
    resource_strengths = jnp.array([0.06, 0.05, 0.07, 0.04, 0.05])

    seed = 42
    rng = jax.random.PRNGKey(seed)

    def reset():
        nonlocal rng, seed
        seed += 1
        rng = jax.random.PRNGKey(seed)
        k1, rng2 = jax.random.split(rng)
        return init_world(
            config, n_initial=150, rng_key=k1,
            resource_centers=resource_centers,
            resource_radii=resource_radii,
            resource_strengths=resource_strengths,
        ), rng2

    world, rng = reset()

    paused = False
    spf = 1  # steps per frame

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_UP:
                    spf = min(spf + 1, 20)
                elif ev.key == pygame.K_DOWN:
                    spf = max(spf - 1, 1)
                elif ev.key == pygame.K_r:
                    world, rng = reset()

        if not paused:
            for _ in range(spf):
                rng, k = jax.random.split(rng)
                world = step(world, config, k)

        _render(screen, font, world, config, spf, clock.get_fps())
        pygame.display.flip()
        clock.tick(TARGET_FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
