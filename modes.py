"""Normal modes of the circular drum: the "pure notes" that every vibration is made of.

A mode (m, n) is J_m(k r) cos(m theta): m nodal diameters and n nodal circles (the rim
counts as one). k is fixed by the n-th zero of the Bessel function J_m, so the rim
stays still. Bessel functions are computed with NumPy only.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap

from main import C, GAMMA, RADIUS, simulate, strike

# Diverging map: blue = skin below rest, red = above, neutral grey = at rest.
CMAP = LinearSegmentedColormap.from_list("skin", ["#104281", "#2a78d6", "#f0efec",
                                                  "#e34948", "#8a1f1f"])
INK, MUTED, BLUE = "#0b0b0b", "#898781", "#2a78d6"


def bessel_j(m, x):
    """J_m(x) from its integral form; the trapezoidal rule converges very fast here."""
    tau = np.linspace(0, np.pi, 129)
    weights = np.full(tau.size, 1.0)
    weights[[0, -1]] = 0.5
    x = np.asarray(x, dtype=float)
    return np.cos(m * tau - x[..., None] * np.sin(tau)) @ weights / (tau.size - 1)


@lru_cache(maxsize=None)
def bessel_zeros(m, x_max=30.0):
    """All positive zeros of J_m below x_max (scan for sign changes, then bisect)."""
    x = np.arange(max(m, 0.5), x_max, 0.1)      # J_m has no zeros in (0, m]
    y = bessel_j(m, x)
    change = np.nonzero(y[:-1] * y[1:] < 0)[0]
    low, high = x[change], x[change + 1]
    for _ in range(50):
        mid = (low + high) / 2
        left = bessel_j(m, low) * bessel_j(m, mid) <= 0
        low, high = np.where(left, low, mid), np.where(left, mid, high)
    return tuple((low + high) / 2)


def wavenumber(m, n):
    return bessel_zeros(m)[n - 1] / RADIUS


@lru_cache(maxsize=None)
def _peak(m, n):
    """Largest value of the radial part, used to scale every mode to a maximum of 1."""
    return np.abs(bessel_j(m, wavenumber(m, n) * np.linspace(0, RADIUS, 600))).max()


def mode_shape(m, n, X, Y, angle=0.0):
    """Shape of mode (m, n) with maximum 1, zero outside the drum."""
    r, theta = np.hypot(X, Y), np.arctan2(Y, X)
    shape = bessel_j(m, wavenumber(m, n) * r) * np.cos(m * (theta - angle)) / _peak(m, n)
    return np.where(r < RADIUS, shape, 0.0)


def time_factor(m, n, t):
    """Damped oscillation of one mode, released from rest with amplitude 1."""
    natural = C * wavenumber(m, n)
    damped = np.sqrt(natural**2 - GAMMA**2 / 4)
    return np.exp(-GAMMA * t / 2) * (np.cos(damped * t)
                                     + GAMMA / (2 * damped) * np.sin(damped * t))


def decompose(initial, x_max=30.0):
    """Split an initial shape into modes: a list of (amplitude, m, n, angle), strongest first.

    Each amplitude is the projection of the shape onto the mode, integrated in polar
    coordinates (Gauss-Legendre in r, uniform in theta).
    """
    nodes, weights = np.polynomial.legendre.leggauss(80)
    r = (nodes + 1) / 2 * RADIUS
    weights = weights * RADIUS / 2 * r                    # area element r dr
    theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    values = initial(r[:, None] * np.cos(theta), r[:, None] * np.sin(theta))

    result = []
    m = 0
    while bessel_zeros(m, x_max):
        for n in range(1, len(bessel_zeros(m, x_max)) + 1):
            radial = bessel_j(m, wavenumber(m, n) * r) / _peak(m, n)
            norm = weights @ radial**2 * (1.0 if m == 0 else 0.5) * theta.size
            cosine = weights @ (radial * (values @ np.cos(m * theta))) / norm
            sine = weights @ (radial * (values @ np.sin(m * theta))) / norm
            if m == 0:
                result.append((float(cosine), 0, n, 0.0))
            else:
                result.append((float(np.hypot(cosine, sine)), m, n,
                               float(np.arctan2(sine, cosine) / m)))
        m += 1
    return sorted(result, key=lambda mode: -abs(mode[0]))


def rebuild(modes, X, Y, t):
    """Displacement at time t as the sum of the given modes."""
    return sum(a * time_factor(m, n, t) * mode_shape(m, n, X, Y, angle)
               for a, m, n, angle in modes)


def _grid(points=161):
    x = np.linspace(-RADIUS, RADIUS, points)
    return np.meshgrid(x, x)


def _drum(ax, z, X, Y, limit, title, nodes=False):
    """Top view of the skin; returns the image so animations can update it."""
    image = ax.imshow(np.where(np.hypot(X, Y) < RADIUS, z, np.nan), cmap=CMAP,
                      vmin=-limit, vmax=limit, origin="lower",
                      extent=(-RADIUS, RADIUS, -RADIUS, RADIUS), interpolation="bilinear")
    if nodes:     # lines that never move
        ax.contour(X, Y, np.where(np.hypot(X, Y) < 0.985 * RADIUS, z, np.nan), [0],
                   colors=INK, linewidths=1, linestyles="dashed")
    ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False, color=INK, lw=2))
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    return image


def gallery():
    X, Y = _grid(301)
    fig, axes = plt.subplots(3, 4, figsize=(11, 9.2), layout="constrained")
    base = wavenumber(0, 1)
    for m, row in enumerate(axes):
        for n, ax in enumerate(row, start=1):
            _drum(ax, mode_shape(m, n, X, Y), X, Y, 1,
                  f"m={m}, n={n}   ·   {wavenumber(m, n) / base:.2f} × f₀", nodes=True)
    fig.suptitle("Normal modes of a round drum  (dashed = nodal lines, which never move)\n"
                 "Frequencies are not whole multiples of the lowest one, f₀: "
                 "that is why a drum does not sound like a string", fontsize=12)
    return fig


def _clock(frames, step):
    return [i * step for i in range(frames)]


def interference(frames=120):
    """Two modes and their sum: the bump travels from side to side as they drift apart."""
    X, Y = _grid()
    first, second = mode_shape(0, 1, X, Y), mode_shape(1, 1, X, Y)
    w1, w2 = C * wavenumber(0, 1), C * wavenumber(1, 1)
    times = _clock(frames, 4 * np.pi / (w2 - w1) / frames)   # two full beats

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), height_ratios=[3, 1.2],
                             layout="constrained")
    images = [_drum(axes[0, 0], first, X, Y, 1.5, "mode (0,1)"),
              _drum(axes[0, 1], second, X, Y, 1.5, f"mode (1,1): {w2 / w1:.2f}× faster"),
              _drum(axes[0, 2], first + second, X, Y, 1.5, "sum = interference")]
    for ax in axes[1]:
        ax.remove()
    trace = fig.add_subplot(axes[1, 0].get_gridspec()[1, :])
    fine = np.linspace(0, times[-1], 800)
    middle = X.shape[0] // 2
    for column, side, colour in ((int(0.72 * (X.shape[1] - 1)), "right", "#2a78d6"),
                                 (int(0.28 * (X.shape[1] - 1)), "left", "#eb6834")):
        trace.plot(fine, first[middle, column] * np.cos(w1 * fine)
                   + second[middle, column] * np.cos(w2 * fine), color=colour, lw=2,
                   label=f"{side} point")
        axes[0, 2].plot(X[middle, column], 0, "o", ms=8, color=colour, mec="white", mew=2)
    now = trace.axvline(0, color=INK, lw=1)
    trace.legend(loc="upper right", ncols=2, frameon=False, fontsize=8)
    trace.set_ylim(-1.8, 2.6)
    trace.set_xlabel("time (undamped): one side is loud while the other is quiet, then they swap")
    trace.spines[["top", "right"]].set_visible(False)

    def draw(i):
        a, b = first * np.cos(w1 * times[i]), second * np.cos(w2 * times[i])
        for image, z in zip(images, (a, b, a + b)):
            image.set_data(np.where(np.hypot(X, Y) < RADIUS, z, np.nan))
        now.set_xdata([times[i]] * 2)

    return fig, FuncAnimation(fig, draw, frames=frames, interval=60)


def strikes():
    """Where you hit decides which notes you hear."""
    X, Y = _grid()
    cases = [("Hit in the centre", lambda x, y: 0.6 * np.exp(-(x**2 + y**2) / (2 * 0.13**2))),
             ("Hit off centre", strike)]
    spectra = [decompose(shape) for _, shape in cases]
    top = max(abs(mode[0]) for modes in spectra for mode in modes)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), width_ratios=[1, 2.6],
                             layout="constrained")
    for (name, shape), modes, (left, right) in zip(cases, spectra, axes):
        _drum(left, shape(X, Y), X, Y, 0.6, name)
        frequency = [wavenumber(m, n) / wavenumber(0, 1) for _, m, n, _ in modes]
        right.vlines(frequency, 0, [abs(a) for a, *_ in modes], color=BLUE, lw=3)
        for a, m, n, _ in modes[:4]:
            right.annotate(f"({m},{n})", (wavenumber(m, n) / wavenumber(0, 1), abs(a)),
                           ha="center", va="bottom", fontsize=8, color=INK)
        right.set_xlim(0, 12.8)
        right.set_ylim(0, top * 1.2)
        right.set_ylabel("amplitude of the mode")
        right.spines[["top", "right"]].set_visible(False)
    axes[0, 1].set_title("A central hit is symmetric, so only the m=0 modes sound", fontsize=10)
    axes[1, 1].set_xlabel("frequency (multiples of the lowest mode)")
    return fig


def decomposition(frames=90, duration=4.5):
    """The finite-difference simulation next to the same motion built from modes."""
    X, Y, _, simulated = simulate(duration=duration, n_frames=frames)
    modes = decompose(strike)
    top = modes[:4]
    times = np.linspace(0, duration, frames)
    shapes = [a * mode_shape(m, n, X, Y, angle) for a, m, n, angle in modes]

    def total(t):
        return sum(time_factor(m, n, t) * shape for (_, m, n, _), shape in zip(modes, shapes))

    fig = plt.figure(figsize=(10, 7), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.7, 1])
    limit, small = 0.22, 1.1 * abs(top[0][0])
    big = [_drum(fig.add_subplot(grid[0, :2]), simulated[0], X, Y, limit,
                 "simulation (finite differences)"),
           _drum(fig.add_subplot(grid[0, 2:]), total(0), X, Y, limit,
                 f"sum of {len(modes)} normal modes (exact theory)")]
    parts = [_drum(fig.add_subplot(grid[1, i]), shapes[i], X, Y, small,
                   f"mode ({m},{n})  ·  {wavenumber(m, n) / wavenumber(0, 1):.2f} × f₀")
             for i, (_, m, n, _) in enumerate(top)]
    fig.suptitle("A drum strike is many simple vibrations at once\n"
                 "bottom: the four strongest ones, each keeping its own rhythm "
                 "(colour scale differs from the top)", fontsize=12)

    def draw(i):
        outside = np.hypot(X, Y) >= RADIUS
        zs = [simulated[i], total(times[i])]
        zs += [shapes[k] * time_factor(m, n, times[i]) for k, (_, m, n, _) in enumerate(top)]
        for image, z in zip(big + parts, zs):
            image.set_data(np.where(outside, np.nan, z))

    return fig, FuncAnimation(fig, draw, frames=frames, interval=60)


def main():
    parser = argparse.ArgumentParser(description="Normal modes and interference of a drum.")
    parser.add_argument("view", choices=["gallery", "interference", "strikes",
                                         "decomposition", "all"])
    parser.add_argument("--save", metavar="DIR", help="write PNG/GIF files instead of showing")
    args = parser.parse_args()
    views = {"gallery": gallery, "interference": interference, "strikes": strikes,
             "decomposition": decomposition}
    for name in (views if args.view == "all" else [args.view]):
        result = views[name]()
        fig, animation = result if isinstance(result, tuple) else (result, None)
        if args.save:
            out = Path(args.save)
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{name}.{'gif' if animation else 'png'}"
            if animation:
                animation.save(path, writer="pillow", fps=15, dpi=85)
            else:
                fig.savefig(path, dpi=110)
            print(f"Saved {path}")
        else:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
