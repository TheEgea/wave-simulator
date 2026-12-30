# 2D Damped Wave Equation Simulator

![Waves bouncing on a circular drum skin](docs/img/wave.gif)

**Live demo in the browser:** https://theegea.github.io/drum/ (strike the skin and listen; code in [TheEgea/drum](https://github.com/TheEgea/drum)).

This project simulates the vibration of a circular drum skin using the damped wave equation:

$$u_{tt} + \gamma u_t = c^2 \nabla^2 u$$

where:
- $u(x, y, t)$ is the vertical displacement.
- $\gamma$ is the damping coefficient.
- $c$ is the wave speed.
- $\nabla^2 u$ is the Laplacian of the displacement.

## Features

- **Numerical Method**: Explicit finite difference scheme for the 2D wave equation.
- **Boundary Conditions**: Fixed boundary condition ($u=0$) on a circular domain.
- **Stability**: Automatically calculates and verifies the Courant-Friedrichs-Lewy (CFL) condition to ensure numerical stability.
- **Initial Condition**: A Gaussian impulse applied off-center to simulate a drum strike.
- **Visualization**: 3D surface animation using Matplotlib.

## Requirements

Python 3 with NumPy, Matplotlib, Pillow (GIF export) and pytest (tests):

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

### Interactive Animation
To see the real-time 3D animation in a window:
```bash
python main.py
```

### Save as GIF
To export the animation as a GIF file:
```bash
python main.py --save
```

## Normal modes and interference

Any vibration of the drum is a sum of "pure notes", the normal modes
$J_m(k_{mn}r)\cos m\theta$, where $k_{mn}R$ is the $n$-th zero of the Bessel function $J_m$.

```bash
python modes.py gallery        # the first 12 modes and their nodal lines
python modes.py interference   # two modes added: the bump moves from side to side
python modes.py strikes        # centre vs off-centre hit: which modes each one excites
python modes.py decomposition  # the simulation next to the same motion built from modes
python modes.py all --save output
```

The exact modes are also an independent check of the solver (run `pytest`). The square grid only approximates the round rim, so the two
drift apart slowly.

## Mathematical Implementation

1. **Discretization**: The Laplacian $\nabla^2 u$ is approximated using the standard five-point stencil.
2. **Time Stepping**: The second-order time derivative $u_{tt}$ is approximated using central differences, and the damping term $u_t$ with a central difference.
3. **CFL Condition**: For stability in 2D, the time step $\Delta t$ must satisfy $\Delta t \le \frac{\Delta x}{c \sqrt{2}}$.
4. **Domain**: A circular mask enforces $u=0$ for all $(x, y)$ where $x^2 + y^2 \ge R^2$ (the circle is approximated on the square grid).

## What this demonstrates

- **Numerical Physics**: Ability to translate partial differential equations (PDEs) into discrete computational algorithms.
- **Stability Analysis**: Understanding the constraints of explicit numerical methods (CFL condition).
- **Data Visualization**: Proficiency in using Matplotlib for complex 3D animations.
