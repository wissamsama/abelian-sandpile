"""Generate the figures and the table shown in the README.

Usage: python scripts/make_figures.py [--out docs/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from sandpile import add_grain, count_spanning_trees, identity, recurrent_configurations  # noqa: E402
from sandpile.core import stabilize  # noqa: E402

INK = "#191919"
INK_SECONDARY = "#666666"
BLUE = "#257de0"
# Ordinal blue steps for heights 1..4, and the sequential ramp for counts.
HEIGHT_STEPS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def figure_identity(out: Path, size: int = 200) -> None:
    """Neutral element of the sandpile group on a size x size box."""
    e = identity((size, size))
    fig, ax = plt.subplots(figsize=(6, 6.4))
    image = ax.imshow(e, cmap=ListedColormap(HEIGHT_STEPS), vmin=0.5, vmax=4.5)
    ax.set_axis_off()
    ax.set_title(f"Identity of the sandpile group on a {size}×{size} box", loc="left")
    bar = fig.colorbar(image, ax=ax, ticks=[1, 2, 3, 4], fraction=0.046, pad=0.02)
    bar.set_label("height η(x)")
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "identity.png", dpi=110)
    plt.close(fig)


def recurrent_start(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """A recurrent configuration: stabilize a configuration above z_max."""
    two_d = 2 * len(shape)
    return stabilize(rng.integers(two_d, 2 * two_d, size=shape))[0]


def figure_avalanche(out: Path, size: int = 128, seed: int = 3) -> None:
    """Toppling numbers of the largest avalanche among a few hundred grains."""
    rng = np.random.default_rng(seed)
    eta = recurrent_start((size, size), rng)
    best, best_eta, best_site = -1, eta, (0, 0)
    for _ in range(400):
        site = tuple(int(i) for i in rng.integers(size // 4, 3 * size // 4, size=2))
        new_eta, avalanche = add_grain(eta, site)
        if avalanche > best:
            best, best_eta, best_site = avalanche, eta, site
        eta = new_eta
    shifted = best_eta.copy()
    shifted[best_site] += 1
    _, topplings = stabilize(shifted)
    fig, ax = plt.subplots(figsize=(6, 6.4))
    # Sites that never toppled stay on the white surface; the ramp starts at 1.
    ramp = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    ramp.set_bad("#ffffff")
    masked = np.ma.masked_equal(topplings, 0)
    image = ax.imshow(masked, cmap=ramp, vmin=1, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"One avalanche: {best:,} topplings on a {size}×{size} box", loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    bar.set_label("number of topplings of each site (white: none)")
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "avalanche.png", dpi=110)
    plt.close(fig)


def figure_avalanche_sizes(
    out: Path, size: int = 64, burn_in: int = 5_000, samples: int = 50_000, seed: int = 4
) -> None:
    """Empirical distribution of avalanche sizes under the stationary chain."""
    rng = np.random.default_rng(seed)
    eta = recurrent_start((size, size), rng)
    sizes = np.empty(samples, dtype=np.int64)
    sites = rng.integers(0, size, size=(burn_in + samples, 2))
    for t, (i, j) in enumerate(sites):
        eta, s = add_grain(eta, (int(i), int(j)))
        if t >= burn_in:
            sizes[t - burn_in] = s
    positive = sizes[sizes > 0]
    edges = np.unique(np.logspace(0, np.log10(positive.max() + 1), 30).astype(int))
    counts, edges = np.histogram(positive, bins=edges)
    density = counts / (np.diff(edges) * samples)
    centres = np.sqrt(edges[:-1] * edges[1:])
    keep = counts > 0
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(centres[keep], density[keep], "o-", color=BLUE, lw=2, ms=6)
    ax.set_xlabel("avalanche size s (total number of topplings)")
    ax.set_ylabel("P(S = s), log-binned")
    ax.set_title(
        f"Avalanche sizes, {size}×{size} box, {samples:,} grains after {burn_in:,} burn-in",
        loc="left",
    )
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    share_zero = (sizes == 0).mean()
    ax.text(
        0.98,
        0.95,
        f"{share_zero:.0%} of grains cause no toppling",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=INK_SECONDARY,
    )
    fig.tight_layout()
    fig.savefig(out / "avalanche_sizes.png", dpi=110)
    plt.close(fig)


def matrix_tree_table() -> str:
    """|R| (burning algorithm, brute force) against det(Delta)."""
    rows = ["| box | stable configurations | recurrent (burning) | det Δ |", "|---|---|---|---|"]
    for shape in [(4,), (8,), (2, 2), (2, 3), (3, 3), (2, 4), (2, 2, 1), (3, 2, 1)]:
        n_stable = (2 * len(shape)) ** int(np.prod(shape))
        n_recurrent = len(recurrent_configurations(shape))
        rows.append(
            f"| {'×'.join(map(str, shape))} | {n_stable:,} | {n_recurrent:,} | "
            f"{count_spanning_trees(shape):,} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figure_identity(args.out)
    figure_avalanche(args.out)
    figure_avalanche_sizes(args.out)
    table = args.out / "matrix_tree.md"
    table.write_text(matrix_tree_table() + "\n", encoding="utf-8")
    print(f"Figures and {table.name} written to {args.out}")


if __name__ == "__main__":
    main()
