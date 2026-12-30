"""Vibrating circular drum skin: damped wave equation solved with finite differences."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

C, GAMMA, RADIUS = 1.0, 0.35, 1.0   # wave speed, damping, drum radius
N = 101                             # grid points per side
DURATION, FRAMES = 5.0, 100


def strike(X, Y):
    """Default initial shape: an off-centre Gaussian blow, well resolved by the grid."""
    return 0.6 * np.exp(-((X - 0.35)**2 + (Y - 0.25)**2) / (2 * 0.13**2))


def simulate(initial=strike, duration=DURATION, n_frames=FRAMES):
    """Return the grid, the drum mask and n_frames snapshots of the displacement.

    ``initial(X, Y)`` gives the starting shape; the skin starts at rest.
    """
    x = np.linspace(-RADIUS, RADIUS, N)
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    inside = X**2 + Y**2 < RADIUS**2

    dt_max = dx / (C * np.sqrt(2))              # CFL limit for the 2D explicit scheme
    steps = int(np.ceil(duration / (0.9 * dt_max)))
    dt = duration / steps
    assert dt <= dt_max, "unstable time step"

    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]
                           - 4 * u[1:-1, 1:-1]) / dx**2
        return lap

    u = initial(X, Y) * inside
    # Zero initial velocity (second-order accurate first step).
    previous = u + 0.5 * (C * dt)**2 * laplacian(u) * inside

    damping = GAMMA * dt / 2
    keep = set(np.linspace(0, steps, n_frames).round().astype(int))
    frames = []
    for step in range(steps + 1):
        if step in keep:
            frames.append(u.copy())
        new = (2 * u - (1 - damping) * previous + (C * dt)**2 * laplacian(u)) / (1 + damping)
        previous, u = u, new * inside
    return X, Y, inside, frames


def animate(save):
    X, Y, inside, frames = simulate()
    colour_limit, height = 0.22, 0.6            # fixed scales, so frames are comparable
    angle = np.linspace(0, 2 * np.pi, 200)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def draw(i):
        ax.clear()
        z = np.where(inside, frames[i], np.nan)
        ax.plot_surface(X, Y, z, cmap="coolwarm", vmin=-colour_limit, vmax=colour_limit,
                        rstride=2, cstride=2, linewidth=0)
        ax.plot(RADIUS * np.cos(angle), RADIUS * np.sin(angle), 0, color="black", lw=3)
        ax.set_zlim(-height, height)
        ax.set_box_aspect((1, 1, 0.55), zoom=1.45)
        ax.view_init(elev=32, azim=-60)
        ax.set_axis_off()
        ax.set_title("Vibrating drum skin", y=0.92)

    animation = FuncAnimation(fig, draw, frames=len(frames), interval=60)
    if save:
        animation.save("drum_vibration.gif", writer="pillow", fps=16, dpi=85)
        print("Saved drum_vibration.gif")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate a vibrating drum skin.")
    parser.add_argument("--save", action="store_true", help="save the animation as a GIF")
    animate(parser.parse_args().save)
