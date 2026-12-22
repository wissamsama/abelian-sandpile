"""Abelian sandpile model on a box V of Z^d with a sink at the boundary.

Conventions follow the report (report/main.tex):

* a height configuration is an integer array ``eta`` with ``eta(x) >= 1``;
* ``eta`` is stable when ``eta(x) <= 2d`` for every site ``x``;
* toppling an unstable site removes ``2d`` grains from it and gives one to each
  neighbour in V; grains sent outside V fall into the sink.

The toppling matrix is ``Delta[x, x] = 2d`` and ``Delta[x, y] = -1`` for nearest
neighbours, so toppling ``x`` maps ``eta`` to ``eta - Delta[x]``.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import numpy as np


def degree(eta: np.ndarray) -> int:
    """Return 2d, the stability threshold of a box in Z^d."""
    return 2 * eta.ndim


def _neighbour_sum(field: np.ndarray) -> np.ndarray:
    """Sum of ``field`` over the nearest neighbours of each site inside the box."""
    total = np.zeros_like(field)
    for axis in range(field.ndim):
        lower = [slice(None)] * field.ndim
        upper = [slice(None)] * field.ndim
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        total[tuple(upper)] += field[tuple(lower)]
        total[tuple(lower)] += field[tuple(upper)]
    return total


def stabilize(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stabilize ``eta`` and return ``(stable configuration, toppling numbers)``.

    Each pass topples every unstable site as many times in a row as is legal
    for that site alone. By the abelian property (eq. 3.2 of the report) the
    final configuration and the toppling numbers do not depend on this order.
    """
    eta = np.array(eta, dtype=np.int64, copy=True)
    if np.any(eta < 1):
        raise ValueError("heights must be >= 1")
    two_d = degree(eta)
    topplings = np.zeros_like(eta)
    while True:
        # A site of height h topples ceil((h - 2d) / 2d) = (h - 1) // 2d times.
        waves = np.where(eta > two_d, (eta - 1) // two_d, 0)
        if not waves.any():
            return eta, topplings
        topplings += waves
        eta -= two_d * waves
        eta += _neighbour_sum(waves)


def add_grain(eta: np.ndarray, site: tuple[int, ...]) -> tuple[np.ndarray, int]:
    """Addition operator a_x: add one grain at ``site``, stabilize.

    Returns the new stable configuration and the avalanche size (total number
    of topplings).
    """
    eta = np.array(eta, dtype=np.int64, copy=True)
    eta[site] += 1
    stable, topplings = stabilize(eta)
    return stable, int(topplings.sum())


def is_recurrent(eta: np.ndarray) -> bool:
    """Burning algorithm (Dhar; Majumdar and Dhar).

    Fire starts from the sink. A site burns once its height exceeds the number
    of its neighbours in V that are not burnt yet. A stable configuration is
    recurrent if and only if every site burns.
    """
    eta = np.asarray(eta)
    burnt = np.zeros(eta.shape, dtype=bool)
    while True:
        unburnt_neighbours = _neighbour_sum((~burnt).astype(np.int64))
        burnable = ~burnt & (eta > unburnt_neighbours)
        if not burnable.any():
            return bool(burnt.all())
        burnt |= burnable


def stable_configurations(shape: tuple[int, ...]) -> Iterator[np.ndarray]:
    """Enumerate all stable configurations of the box (small boxes only)."""
    two_d = 2 * len(shape)
    for heights in product(range(1, two_d + 1), repeat=int(np.prod(shape))):
        yield np.array(heights, dtype=np.int64).reshape(shape)


def recurrent_configurations(shape: tuple[int, ...]) -> list[np.ndarray]:
    """All recurrent configurations, found by brute force and burning.

    Same rule as :func:`is_recurrent`, run on every stable configuration at
    once: rows are configurations, columns are sites.
    """
    n = int(np.prod(shape))
    two_d = 2 * len(shape)
    adjacency = (toppling_matrix(shape) == -1).astype(np.int64)
    grids = np.meshgrid(*[np.arange(1, two_d + 1)] * n, indexing="ij")
    etas = np.stack([g.ravel() for g in grids], axis=1)
    burnt = np.zeros(etas.shape, dtype=bool)
    for _ in range(n):
        unburnt_neighbours = (~burnt).astype(np.int64) @ adjacency
        burnt |= etas > unburnt_neighbours
    recurrent = etas[burnt.all(axis=1)]
    return [eta.reshape(shape) for eta in recurrent]


def toppling_matrix(shape: tuple[int, ...]) -> np.ndarray:
    """Toppling matrix Delta of the box, sites indexed in C order."""
    n = int(np.prod(shape))
    delta = 2 * len(shape) * np.eye(n, dtype=np.int64)
    index = np.arange(n).reshape(shape)
    for axis in range(len(shape)):
        a = np.take(index, range(shape[axis] - 1), axis=axis).ravel()
        b = np.take(index, range(1, shape[axis]), axis=axis).ravel()
        delta[a, b] = -1
        delta[b, a] = -1
    return delta


def count_spanning_trees(shape: tuple[int, ...]) -> int:
    """det(Delta): by the matrix-tree theorem, the number of spanning trees of
    the box with its boundary glued to the sink."""
    return round(float(np.linalg.det(toppling_matrix(shape).astype(float))))


def identity(shape: tuple[int, ...]) -> np.ndarray:
    """Neutral element of the sandpile group on the box.

    With ``z = eta - 1`` (heights 0..2d-1), the group law is
    ``z (+) w = stab(z + w)``. ``m = 2 z_max - stab(2 z_max)`` is congruent to
    0 modulo the rows of Delta and lies above ``z_max``, so ``stab(m)`` is the
    recurrent representative of 0, that is the identity.
    """
    two_d = 2 * len(shape)
    z_max = np.full(shape, two_d - 1, dtype=np.int64)
    stab_2zmax = stabilize(2 * z_max + 1)[0] - 1
    m = 2 * z_max - stab_2zmax
    return stabilize(m + 1)[0]


def group_sum(eta: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Sandpile group law in the report's heights: stab(eta + xi - 1)."""
    return stabilize(np.asarray(eta) + np.asarray(xi) - 1)[0]
