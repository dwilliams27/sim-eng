"""Spatial hashing for O(N*k) neighbor queries.

Divides the periodic world into cells of size epsilon and only checks
the 3x3 neighborhood. Replaces the O(N^2) pairwise approach.

All operations use fixed-size arrays and are JIT-compatible.
"""

import jax
import jax.numpy as jnp

MAX_PER_CELL = 64
MAX_NEIGHBORS = 128

_OFFSETS_2D = jnp.array([
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],  [0, 0],  [0, 1],
    [1, -1],  [1, 0],  [1, 1],
])


def find_neighbors(pos, alive, epsilon, world_size):
    """Build cell grid and find up to MAX_NEIGHBORS per particle.

    Args:
        pos: (N, 2) particle positions
        alive: (N,) bool mask
        epsilon: SPH support radius (= grid cell size)
        world_size: periodic domain side length

    Returns:
        (N, MAX_NEIGHBORS) int32 — neighbor indices, -1 for empty slots
    """
    N = pos.shape[0]
    grid_size = max(1, int(world_size / epsilon))
    n_cells = grid_size * grid_size

    # --- Build cell list ---
    cell_xy = jnp.floor(pos / epsilon).astype(jnp.int32) % grid_size
    cell_hash = cell_xy[:, 0] * grid_size + cell_xy[:, 1]
    cell_hash = jnp.where(alive, cell_hash, n_cells)  # dead -> sentinel

    order = jnp.argsort(cell_hash)
    sorted_hash = cell_hash[order]

    starts = jnp.searchsorted(sorted_hash, jnp.arange(n_cells + 1), side='left')
    slots = jnp.arange(MAX_PER_CELL)

    def fill_cell(c):
        idx = jnp.minimum(starts[c] + slots, N - 1)
        pids = order[idx]
        return jnp.where(cell_hash[pids] == c, pids, -1)

    cell_list = jax.vmap(fill_cell)(jnp.arange(n_cells + 1))  # (n_cells+1, M)

    # --- Per-particle neighbor query ---
    def query(i):
        pi = pos[i]
        ci = jnp.floor(pi / epsilon).astype(jnp.int32) % grid_size

        nc = (ci + _OFFSETS_2D) % grid_size          # (9, 2)
        nc_hash = nc[:, 0] * grid_size + nc[:, 1]    # (9,)

        cands = cell_list[nc_hash].reshape(-1)        # (9 * M,)
        safe = jnp.maximum(cands, 0)

        r = pos[safe] - pi
        r = r - world_size * jnp.round(r / world_size)
        r_sq = jnp.sum(r ** 2, axis=-1)

        ok = (cands >= 0) & alive[safe] & (r_sq < epsilon ** 2) & (safe != i)

        # Partition valid to front via stable sort on a binary key
        sel = jnp.argsort(jnp.where(ok, 0, 1), stable=True)[:MAX_NEIGHBORS]
        packed = cands[sel]
        n_ok = jnp.sum(ok)
        return jnp.where(jnp.arange(MAX_NEIGHBORS) < n_ok, packed, -1)

    return jax.vmap(query)(jnp.arange(N))
