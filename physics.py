"""
physics.py - Electric field and force calculations using Coulomb's law.

All charges are expected as dicts with keys: "q" (Coulombs), "x", "y" (meters).
"""

import numpy as np

K = 8.99e9  # Coulomb's constant (N·m²/C²)
MIN_DIST = 0.1  # minimum distance to avoid singularities (meters)


def electric_field(charges: list, px: float, py: float) -> np.ndarray | None:
    """
    Compute the total electric field vector at point (px, py).

    Returns a 2D numpy array [Ex, Ey], or None if the point is too close
    to any charge (within MIN_DIST).
    """
    Ex, Ey = 0.0, 0.0
    for charge in charges:
        dx = px - charge["x"]
        dy = py - charge["y"]
        r2 = dx**2 + dy**2
        if r2 < MIN_DIST**2:
            return None
        r = np.sqrt(r2)
        E = K * charge["q"] / r2  # signed: positive charge pushes outward
        Ex += E * dx / r
        Ey += E * dy / r
    return np.array([Ex, Ey])


def net_force(charges: list, idx: int) -> np.ndarray:
    """
    Compute the net electrostatic force on the charge at index idx
    due to all other charges.

    Returns a 2D numpy array [Fx, Fy] in Newtons.
    """
    target = charges[idx]
    Fx, Fy = 0.0, 0.0
    for i, source in enumerate(charges):
        if i == idx:
            continue
        dx = target["x"] - source["x"]
        dy = target["y"] - source["y"]
        r2 = dx**2 + dy**2
        if r2 < 1e-12:
            continue
        r = np.sqrt(r2)
        F = K * target["q"] * source["q"] / r2
        Fx += F * dx / r
        Fy += F * dy / r
    return np.array([Fx, Fy])


def bounding_box(charges: list) -> tuple[float, float, float, float]:
    """
    Return (x_min, x_max, y_min, y_max) of all charge positions.
    """
    xs = [c["x"] for c in charges]
    ys = [c["y"] for c in charges]
    return min(xs), max(xs), min(ys), max(ys)


def grid_field_vectors(
    charges: list,
    x_min: float, x_max: float,
    y_min: float, y_max: float,
    spacing: float
) -> list[tuple]:
    """
    Sample the electric field on a uniform grid over the given bounds.

    Returns a list of tuples (x, y, Ex, Ey, magnitude) for each grid
    point where the field is well-defined (not too close to a charge).
    """
    results = []
    xs = np.arange(x_min, x_max + spacing * 0.5, spacing)
    ys = np.arange(y_min, y_max + spacing * 0.5, spacing)
    for x in xs:
        for y in ys:
            E = electric_field(charges, x, y)
            if E is not None:
                mag = np.linalg.norm(E)
                results.append((float(x), float(y), E[0], E[1], mag))
    return results


def force_vectors(charges: list) -> list[tuple]:
    """
    Compute the net force on each charge.

    Returns a list of tuples (x, y, Fx, Fy, magnitude), one per charge.
    """
    results = []
    for i, charge in enumerate(charges):
        F = net_force(charges, i)
        mag = np.linalg.norm(F)
        results.append((charge["x"], charge["y"], F[0], F[1], mag))
    return results


def trace_field_line(
    charges: list,
    start_x: float, start_y: float,
    x_min: float, x_max: float,
    y_min: float, y_max: float,
    step: float = 0.05,
    max_steps: int = 600,
    forward: bool = True
) -> list[tuple[float, float]]:
    """
    Trace a field line starting at (start_x, start_y) by numerically
    integrating along the electric field direction (RK4).

    forward=True  -> follow E field direction (from positive charges)
    forward=False -> trace against E field (toward negative charges)

    Returns a list of (x, y) points along the line.
    """
    sign = 1.0 if forward else -1.0
    x, y = start_x, start_y
    points = [(x, y)]

    for _ in range(max_steps):
        # RK4 integration
        def direction(px, py):
            E = electric_field(charges, px, py)
            if E is None or np.linalg.norm(E) < 1e-20:
                return None
            return sign * E / np.linalg.norm(E)

        k1 = direction(x, y)
        if k1 is None:
            break

        k2 = direction(x + 0.5 * step * k1[0], y + 0.5 * step * k1[1])
        if k2 is None:
            break

        k3 = direction(x + 0.5 * step * k2[0], y + 0.5 * step * k2[1])
        if k3 is None:
            break

        k4 = direction(x + step * k3[0], y + step * k3[1])
        if k4 is None:
            break

        dx = step * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        dy = step * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6

        x += dx
        y += dy

        # Stop if out of frame bounds
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            break

        # Stop if we've landed on a charge
        hit_charge = False
        for charge in charges:
            if (x - charge["x"])**2 + (y - charge["y"])**2 < MIN_DIST**2:
                hit_charge = True
                break
        if hit_charge:
            break

        points.append((x, y))

    return points
