"""Generate the two animations shown in the README.

* ``avalanche.gif``: one avalanche, pass by pass. In each pass every unstable
  site topples once; by the abelian property the final configuration and the
  toppling numbers are those of :func:`sandpile.stabilize`.
* ``growing_pile.gif``: grains poured one by one on the centre of an empty
  grid, shown as the pile grows.

Usage: python scripts/make_gifs.py [--out docs/figures]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sandpile import add_grain, stabilize
from sandpile.core import _neighbour_sum

WHITE = (255, 255, 255)
INK = (25, 25, 25)
ORANGE = (244, 114, 48)  # sites toppling in the current pass
# Blue ramp for toppling counts (same steps as the static figure).
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Heights of the growing pile: no grain (white), then 1, 2, 3 grains.
PILE_COLOURS = [WHITE, (132, 185, 243), (35, 112, 205), (14, 61, 126)]


def hex_to_rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def ramp_lookup(levels: int) -> np.ndarray:
    """RGB colours for counts 0..levels: white for 0, interpolated blues after."""
    stops = np.array([hex_to_rgb(c) for c in RAMP], dtype=float)
    positions = np.linspace(1, levels, len(stops))
    table = np.empty((levels + 1, 3), dtype=np.uint8)
    table[0] = WHITE
    for channel in range(3):
        values = np.interp(np.arange(1, levels + 1), positions, stops[:, channel])
        table[1:, channel] = values.round()
    return table


def add_caption(frame: np.ndarray, text: str, scale: int) -> Image.Image:
    """Upscale a frame and add a caption strip below it."""
    image = Image.fromarray(frame).resize(
        (frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST
    )
    canvas = Image.new("RGB", (image.width, image.height + 30), WHITE)
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, image.height + 6), text, fill=INK, font=ImageFont.load_default(size=16))
    return canvas


def save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    palette = [frame.convert("P", palette=Image.ADAPTIVE, colors=32) for frame in frames]
    palette[0].save(
        path, save_all=True, append_images=palette[1:], duration=durations, loop=0, optimize=True
    )


def sample(items: list, count: int) -> list:
    """Keep about ``count`` evenly spaced items, always including the last one."""
    if len(items) <= count:
        return items
    indices = np.unique(np.linspace(0, len(items) - 1, count).round().astype(int))
    return [items[i] for i in indices]


def toppling_passes(eta: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (active sites, cumulative topplings) before each pass, then the end state."""
    eta = eta.copy()
    two_d = 2 * eta.ndim
    topplings = np.zeros_like(eta)
    while True:
        active = eta > two_d
        yield eta, active, topplings.copy()
        if not active.any():
            return
        wave = active.astype(np.int64)
        topplings += wave
        eta = eta - two_d * wave + _neighbour_sum(wave)


def largest_avalanche(size: int, seed: int) -> np.ndarray:
    """Same search as the static figure: unstable configuration just after the grain."""
    rng = np.random.default_rng(seed)
    two_d = 4
    eta = stabilize(rng.integers(two_d, 2 * two_d, size=(size, size)))[0]
    best, best_start = -1, eta
    for _ in range(400):
        site = tuple(int(i) for i in rng.integers(size // 4, 3 * size // 4, size=2))
        new_eta, avalanche = add_grain(eta, site)
        if avalanche > best:
            best = avalanche
            best_start = eta.copy()
            best_start[site] += 1
        eta = new_eta
    return best_start


def avalanche_gif(out: Path, size: int = 128, seed: int = 3, frames: int = 140) -> Path:
    start = largest_avalanche(size, seed)
    states = list(toppling_passes(start))
    final = states[-1][2]
    np.testing.assert_array_equal(final, stabilize(start)[1])  # abelian property
    lookup = ramp_lookup(int(final.max()))
    images = []
    kept = sample(list(enumerate(states)), frames)
    for step, (_, active, topplings) in kept:
        rgb = lookup[topplings]
        rgb[active] = ORANGE
        caption = f"pass {step:>3} / {len(states) - 1}   ·   {int(topplings.sum()):>6,} topplings"
        images.append(add_caption(rgb, caption, scale=3))
    durations = [60] * (len(images) - 1) + [2500]
    path = out / "avalanche.gif"
    save_gif(images, durations, path)
    return path


def growing_pile_gif(out: Path, grains: int = 2**17, size: int = 311, frames: int = 100) -> Path:
    eta = np.ones((size, size), dtype=np.int64)  # height 1 = no grain
    centre = (size // 2, size // 2)
    images, poured = [], 0
    for k in range(1, frames + 1):
        target = round(grains * (k / frames) ** 2)  # radius grows linearly with k
        eta[centre] += target - poured
        poured = target
        eta = stabilize(eta)[0]
        border = np.concatenate([eta[0], eta[-1], eta[:, 0], eta[:, -1]])
        assert (border == 1).all(), "the pile reached the boundary: enlarge the grid"
        rgb = np.array(PILE_COLOURS, dtype=np.uint8)[eta - 1]
        images.append(add_caption(rgb, f"{poured:>6,} grains poured on the centre", scale=2))
    durations = [80] * (len(images) - 1) + [3000]
    path = out / "growing_pile.gif"
    save_gif(images, durations, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (avalanche_gif(args.out), growing_pile_gif(args.out)):
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
