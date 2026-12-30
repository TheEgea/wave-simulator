import numpy as np
import pytest

import main
import modes


def test_bessel_zeros_match_tables():
    assert modes.bessel_zeros(0)[:3] == pytest.approx([2.404826, 5.520078, 8.653728], abs=1e-6)
    assert modes.bessel_zeros(1)[0] == pytest.approx(3.831706, abs=1e-6)
    assert modes.bessel_zeros(5)[0] == pytest.approx(8.771484, abs=1e-6)


def test_a_mode_decomposes_into_itself():
    found = modes.decompose(lambda x, y: 0.3 * modes.mode_shape(2, 2, x, y, angle=0.4))
    amplitude, m, n, angle = found[0]
    assert (m, n) == (2, 2)
    assert amplitude == pytest.approx(0.3, abs=1e-6)
    assert angle == pytest.approx(0.4, abs=1e-6)
    assert max(abs(a) for a, *_ in found[1:]) < 1e-6


def test_central_hit_only_excites_symmetric_modes():
    found = modes.decompose(lambda x, y: np.exp(-(x**2 + y**2) / 0.05))
    assert max(abs(a) for a, m, *_ in found if m > 0) < 1e-10


def test_modes_rebuild_the_strike():
    X, Y = modes._grid(81)
    inside = np.hypot(X, Y) < main.RADIUS
    built = modes.rebuild(modes.decompose(main.strike), X, Y, 0.0)
    assert np.abs(built - main.strike(X, Y))[inside].max() < 0.01


@pytest.mark.parametrize("m,n", [(0, 1), (1, 1), (0, 2)])
def test_simulation_follows_the_analytic_mode(m, n):
    """Independent check of the finite-difference solver against exact theory."""
    X, Y, inside, frames = main.simulate(
        initial=lambda x, y: modes.mode_shape(m, n, x, y), duration=3.0, n_frames=60)
    shape = modes.mode_shape(m, n, X, Y)
    measured = [(f * shape)[inside].sum() / (shape[inside]**2).sum() for f in frames]
    # frames are taken at the nearest solver step, so compare at those exact times
    steps = int(np.ceil(3.0 / (0.9 * (X[0, 1] - X[0, 0]) / (main.C * np.sqrt(2)))))
    times = np.linspace(0, steps, 60).round() * 3.0 / steps
    # the square grid only approximates the circle, hence the tolerance
    assert np.abs(measured - modes.time_factor(m, n, times)).max() < 0.12
