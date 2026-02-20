"""
scene.py - Animated Manim visualization of electric fields and forces.

Animation sequence:
  1. Charges appear with labels
  2. For each pair: distance line + Coulomb formula + result → force arrows drawn
  3. E field: sample point computation with tip-to-tail vector addition → all grid vectors appear
  4. Field lines traced (if enabled)

Run with:
    manim -pql scene.py ElectricFieldScene      # low quality preview
    manim -pqh scene.py ElectricFieldScene      # high quality
    manim -pqk scene.py ElectricFieldScene      # 4K
"""

import json
import numpy as np
import math
from manim import (
    MovingCameraScene,
    Arrow, Dot, Text, MathTex, VMobject, VGroup,
    DashedLine, NumberPlane,
    Create, Write, FadeIn, FadeOut, GrowArrow, LaggedStart,
    RED, BLUE, YELLOW, GREEN, WHITE, BLUE_C, GRAY,
    UP, DOWN, LEFT, RIGHT,
)

from physics import (
    electric_field, net_force, bounding_box,
    grid_field_vectors, trace_field_line,
    K,
)

CONFIG_PATH = "charges.json"

CHARGE_RADIUS    = 0.15
POSITIVE_COLOR   = RED
NEGATIVE_COLOR   = BLUE
FIELD_VEC_COLOR  = YELLOW
FORCE_VEC_COLOR  = GREEN
FIELD_LINE_COLOR = "#88BBFF"
CALC_TEXT_COLOR  = WHITE


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def sci_tex(val: float, digits: int = 2) -> str:
    """Format a number as a LaTeX scientific-notation string."""
    if val == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    coeff = val / 10 ** exp
    if -2 <= exp <= 2:
        return f"{val:.{digits + 1}g}"
    return rf"{coeff:.{digits}f} \times 10^{{{exp}}}"


def charge_tex(q: float) -> str:
    """Format a charge value compactly for use inside a LaTeX expression."""
    aq = abs(q)
    sign = "+" if q > 0 else "-"
    if aq >= 1e-3:
        return rf"{sign}{aq * 1e3:.3g}\,\text{{mC}}"
    if aq >= 1e-6:
        return rf"{sign}{aq * 1e6:.3g}\,\mu\text{{C}}"
    if aq >= 1e-9:
        return rf"{sign}{aq * 1e9:.3g}\,\text{{nC}}"
    return rf"{sign}{sci_tex(aq)}\,\text{{C}}"


def format_charge_label(q: float) -> str:
    """Human-readable charge string for Text objects (Unicode, no LaTeX)."""
    aq = abs(q)
    sign = "+" if q > 0 else "-"
    if aq >= 1e-3:
        return f"{sign}{aq * 1e3:.3g} mC"
    if aq >= 1e-6:
        return f"{sign}{aq * 1e6:.3g} \u03bcC"
    if aq >= 1e-9:
        return f"{sign}{aq * 1e9:.3g} nC"
    return f"{q:.2e} C"


def _make_force_arrow(charge: dict, F_vec: np.ndarray, arrow_scale: float) -> Arrow | None:
    mag = np.linalg.norm(F_vec)
    if mag < 1e-20:
        return None
    ux, uy = F_vec[0] / mag, F_vec[1] / mag
    length = arrow_scale * 1.2
    start = np.array([
        charge["x"] + CHARGE_RADIUS * ux,
        charge["y"] + CHARGE_RADIUS * uy,
        0,
    ])
    end = start + np.array([ux * length, uy * length, 0])
    return Arrow(
        start=start, end=end, buff=0,
        max_tip_length_to_length_ratio=0.35,
        stroke_width=2.5,
        color=FORCE_VEC_COLOR,
    )


def _make_field_arrow(x, y, Ex, Ey, mag, arrow_scale, t) -> Arrow:
    length = arrow_scale * (0.3 + 0.7 * t)
    ux, uy = Ex / mag, Ey / mag
    start = np.array([x, y, 0])
    end = start + np.array([ux * length, uy * length, 0])
    return Arrow(
        start=start, end=end, buff=0,
        max_tip_length_to_length_ratio=0.35,
        stroke_width=1.5,
        color=FIELD_VEC_COLOR,
    )


# ── Scene ─────────────────────────────────────────────────────────────────────

class ElectricFieldScene(MovingCameraScene):

    def construct(self):
        cfg        = load_config()
        charges    = cfg["charges"]
        display    = cfg["display"]
        scene_cfg  = cfg["scene"]

        # ── Camera setup ──────────────────────────────────────────────────────
        x_min, x_max, y_min, y_max = bounding_box(charges)
        padding  = scene_cfg.get("padding", 2.0)
        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2

        manual_fw = scene_cfg.get("frame_width")
        if scene_cfg.get("auto_scale", True) and manual_fw is None:
            phys_w = (x_max - x_min) + 2 * padding
            phys_h = (y_max - y_min) + 2 * padding
            aspect = 16 / 9
            fw = phys_h * aspect if phys_w / max(phys_h, 1e-6) < aspect else phys_w
            fh = fw / aspect
        else:
            fw = float(manual_fw) if manual_fw else 14.0
            fh = fw * 9 / 16

        self.camera.frame.set_width(fw)
        self.camera.frame.move_to([cx, cy, 0])

        frame_x_min = cx - fw / 2
        frame_x_max = cx + fw / 2
        frame_y_min = cy - fh / 2
        frame_y_max = cy + fh / 2

        arrow_scale = display.get("arrow_scale", 0.5)
        font_size   = max(16, int(fw * 2.5))

        # Vertical position for computation text (lower band of frame)
        panel_y = frame_y_min + fh * 0.17

        # ── Background grid ───────────────────────────────────────────────────
        if scene_cfg.get("show_grid", True):
            step = scene_cfg.get("grid_step", 1)
            grid = NumberPlane(
                x_range=[math.floor(frame_x_min), math.ceil(frame_x_max), step],
                y_range=[math.floor(frame_y_min), math.ceil(frame_y_max), step],
                background_line_style={
                    "stroke_color": "#444444",
                    "stroke_width": 1.0,
                    "stroke_opacity": 0.8,
                },
                axis_config={
                    "stroke_color": "#888888",
                    "stroke_width": 1.5,
                    "include_numbers": True,
                    "font_size": int(font_size * 0.6),
                },
                faded_line_ratio=0,  # no subdivisions between grid lines
            )
            self.add(grid)

        # ── Phase 1: Charges ──────────────────────────────────────────────────
        charge_dots    = []
        charge_labels  = []   # value labels above each dot  (+1 μC, etc.)
        charge_id_lbls = []   # identifier labels below each dot (q₁, q₂, etc.)

        for idx, charge in enumerate(charges):
            color = POSITIVE_COLOR if charge["q"] > 0 else NEGATIVE_COLOR
            dot   = Dot([charge["x"], charge["y"], 0], radius=CHARGE_RADIUS, color=color)
            charge_dots.append(dot)

            if display.get("charge_labels", True):
                # Value label above dot
                lbl = Text(format_charge_label(charge["q"]), font_size=font_size)
                lbl.move_to([
                    charge["x"],
                    charge["y"] + CHARGE_RADIUS + lbl.height / 2 + 0.12,
                    0,
                ])
                charge_labels.append(lbl)

            # q_i identifier label below dot (always shown)
            id_lbl = MathTex(rf"q_{{{idx + 1}}}", font_size=font_size, color=color)
            id_lbl.move_to([
                charge["x"],
                charge["y"] - CHARGE_RADIUS - id_lbl.height / 2 - 0.12,
                0,
            ])
            charge_id_lbls.append(id_lbl)

        self.play(*[FadeIn(d) for d in charge_dots])
        write_anims = [Write(l) for l in charge_id_lbls]
        if charge_labels:
            write_anims += [Write(l) for l in charge_labels]
        self.play(*write_anims)
        self.wait(0.5)

        # ── Phase 2: Force computation ────────────────────────────────────────
        kept_force_arrows = VGroup()

        if display.get("force_vectors", True) and len(charges) > 1:
            for i in range(len(charges)):
                for j in range(i + 1, len(charges)):
                    ci, cj = charges[i], charges[j]
                    pi = np.array([ci["x"], ci["y"], 0])
                    pj = np.array([cj["x"], cj["y"], 0])

                    # Geometry
                    dx   = ci["x"] - cj["x"]
                    dy   = ci["y"] - cj["y"]
                    r    = np.sqrt(dx**2 + dy**2)
                    r2   = r ** 2
                    F_scalar = K * abs(ci["q"] * cj["q"]) / r2

                    # Perpendicular offset for the distance label
                    perp = np.array([dy, -dx, 0]) / r  # points "upward" for horizontal pairs

                    # Distance line
                    dist_line  = DashedLine(pi, pj, stroke_width=1.5, dash_length=0.15, color=GRAY)
                    dist_label = MathTex(
                        rf"r = {r:.2f}\,\text{{m}}",
                        font_size=int(font_size * 0.85),
                        color=CALC_TEXT_COLOR,
                    )
                    dist_label.move_to((pi + pj) / 2 + perp * 0.4)

                    # General formula
                    formula = MathTex(
                        r"F = \frac{k\,|q_1|\,|q_2|}{r^2}",
                        font_size=font_size,
                        color=CALC_TEXT_COLOR,
                    )
                    formula.move_to([cx, panel_y + 0.55, 0])

                    # Plugged-in values
                    plugged = MathTex(
                        rf"= \frac{{({sci_tex(K)})({charge_tex(abs(ci['q']))})({charge_tex(abs(cj['q']))})}}"
                        rf"{{({r:.2f}\,\text{{m}})^2}}",
                        font_size=int(font_size * 0.82),
                        color=CALC_TEXT_COLOR,
                    )
                    plugged.next_to(formula, DOWN, buff=0.2)
                    # Clamp width to frame if formula is very long
                    if plugged.width > fw * 0.88:
                        plugged.scale_to_fit_width(fw * 0.88)

                    # Numeric result
                    result = MathTex(
                        rf"|F| = {sci_tex(F_scalar)}\,\text{{N}}",
                        font_size=font_size,
                        color=CALC_TEXT_COLOR,
                    )
                    result.next_to(plugged, DOWN, buff=0.2)

                    # Animate calculation step by step
                    self.play(Create(dist_line), Write(dist_label), run_time=0.8)
                    self.play(Write(formula), run_time=0.9)
                    self.play(Write(plugged), run_time=0.9)
                    self.play(Write(result), run_time=0.7)
                    self.wait(0.7)

                    # Draw force arrows on both charges
                    arrows_this_pair = []
                    for idx in (i, j):
                        F_vec = net_force(charges, idx)
                        arr   = _make_force_arrow(charges[idx], F_vec, arrow_scale)
                        if arr is not None:
                            arrows_this_pair.append(arr)

                    if arrows_this_pair:
                        self.play(*[GrowArrow(a) for a in arrows_this_pair], run_time=0.8)
                        for a in arrows_this_pair:
                            kept_force_arrows.add(a)

                    self.wait(0.4)
                    self.play(FadeOut(dist_line, dist_label, formula, plugged, result), run_time=0.5)

        # ── Phase 3: E field sample computation ───────────────────────────────
        if display.get("field_vectors", True):

            # Pick a sample point well away from all charges
            candidates = [
                (cx,          cy + fh * 0.28),
                (cx,          cy - fh * 0.28),
                (cx + fw * 0.28, cy),
                (cx - fw * 0.28, cy),
            ]
            sample_px, sample_py = candidates[0]
            for cpx, cpy in candidates:
                min_d = min(
                    np.hypot(cpx - c["x"], cpy - c["y"]) for c in charges
                )
                if min_d > 0.6:
                    sample_px, sample_py = cpx, cpy
                    break

            E_sample = electric_field(charges, sample_px, sample_py)

            if E_sample is not None:
                # Sample point marker
                sample_dot = Dot([sample_px, sample_py, 0], radius=0.08, color=WHITE)
                p_label    = MathTex("P", font_size=font_size, color=WHITE)
                p_label.next_to(sample_dot, RIGHT, buff=0.12)
                self.play(FadeIn(sample_dot), Write(p_label))

                # Distance lines + labels from each charge to P
                dist_group = VGroup()
                for idx, charge in enumerate(charges):
                    pc  = np.array([charge["x"], charge["y"], 0])
                    ps  = np.array([sample_px, sample_py, 0])
                    rv  = ps[:2] - pc[:2]
                    r   = np.linalg.norm(rv)
                    perp = np.array([-rv[1], rv[0], 0]) / r * 0.3

                    dline  = DashedLine(pc, ps, stroke_width=1.5, dash_length=0.1, color=GRAY)
                    dlabel = MathTex(
                        rf"r_{{{idx + 1}}} = {r:.2f}\,\text{{m}}",
                        font_size=int(font_size * 0.8),
                        color=CALC_TEXT_COLOR,
                    )
                    dlabel.move_to((pc + ps) / 2 + perp)
                    dist_group.add(dline, dlabel)

                self.play(Create(dist_group), run_time=1.0)

                # Formula
                e_formula = MathTex(
                    r"\vec{E}_{\text{total}} = \sum_i \frac{k\,q_i}{r_i^2}\,\hat{r}_i",
                    font_size=font_size,
                    color=CALC_TEXT_COLOR,
                )
                e_formula.move_to([cx, panel_y + 0.4, 0])
                self.play(Write(e_formula), run_time=0.9)

                # Magnitude result
                E_mag    = np.linalg.norm(E_sample)
                e_result = MathTex(
                    rf"\left|\vec{{E}}\right| = {sci_tex(E_mag)}\,\text{{N/C}}",
                    font_size=font_size,
                    color=CALC_TEXT_COLOR,
                )
                e_result.move_to([cx, panel_y - 0.15, 0])
                self.play(Write(e_result), run_time=0.7)
                self.wait(0.5)

                # Tip-to-tail superposition at point P
                contributions = [
                    (electric_field([c], sample_px, sample_py), c)
                    for c in charges
                ]
                contributions = [(E, c) for E, c in contributions if E is not None]

                if len(contributions) >= 2:
                    max_comp = max(np.linalg.norm(E) for E, _ in contributions)
                    max_comp = max(max_comp, 1e-20)
                    disp_len = arrow_scale * 1.1

                    tip_arrows = VGroup()
                    tip = np.array([sample_px, sample_py, 0])

                    for E_c, charge in contributions:
                        E_mag_c = np.linalg.norm(E_c)
                        if E_mag_c < 1e-20:
                            continue
                        e_scaled = E_c / max_comp * disp_len
                        tip_end  = tip + np.array([e_scaled[0], e_scaled[1], 0])
                        color    = POSITIVE_COLOR if charge["q"] > 0 else BLUE_C
                        e_arr = Arrow(
                            tip, tip_end, buff=0,
                            max_tip_length_to_length_ratio=0.35,
                            stroke_width=2.0,
                            color=color,
                        )
                        tip_arrows.add(e_arr)
                        self.play(GrowArrow(e_arr), run_time=0.6)
                        tip = tip_end

                    # Resultant arrow (origin → final tip)
                    e_total_scaled = E_sample / max_comp * disp_len
                    result_end = np.array([sample_px, sample_py, 0]) + np.array(
                        [e_total_scaled[0], e_total_scaled[1], 0]
                    )
                    resultant = Arrow(
                        np.array([sample_px, sample_py, 0]), result_end,
                        buff=0,
                        max_tip_length_to_length_ratio=0.4,
                        stroke_width=3.0,
                        color=FIELD_VEC_COLOR,
                    )
                    self.play(GrowArrow(resultant), run_time=0.7)
                    self.wait(0.8)
                    self.play(FadeOut(tip_arrows, resultant), run_time=0.5)

                # Clean up sample computation
                self.play(
                    FadeOut(dist_group, e_formula, e_result, sample_dot, p_label),
                    run_time=0.6,
                )

            # Draw ALL field vectors
            spacing = display.get("grid_spacing", 0.75)
            vecs    = grid_field_vectors(
                charges,
                frame_x_min, frame_x_max,
                frame_y_min, frame_y_max,
                spacing,
            )

            field_arrows = []
            if vecs:
                mags      = [v[4] for v in vecs if v[4] > 0]
                max_mag   = max(mags) if mags else 1.0
                min_mag   = min(mags) if mags else 1.0
                log_range = np.log10(max_mag / max(min_mag, 1e-30))

                for x, y, Ex, Ey, mag in vecs:
                    if mag < 1e-20:
                        continue
                    t   = np.log10(mag / max(min_mag, 1e-30)) / log_range if log_range > 0 else 1.0
                    arr = _make_field_arrow(x, y, Ex, Ey, mag, arrow_scale, t)
                    field_arrows.append(arr)

            if field_arrows:
                self.play(
                    LaggedStart(*[Create(a) for a in field_arrows], lag_ratio=0.01),
                    run_time=3.0,
                )

        # ── Phase 4: Field lines ──────────────────────────────────────────────
        if display.get("field_lines", False):
            n_lines     = display.get("n_field_lines", 12)
            pos_charges = [c for c in charges if c["q"] > 0]
            neg_charges = [c for c in charges if c["q"] < 0]
            sources     = pos_charges if pos_charges else neg_charges
            forward     = bool(pos_charges)

            field_line_paths = []
            for charge in sources:
                for i in range(n_lines):
                    angle = 2 * np.pi * i / n_lines
                    sx    = charge["x"] + 0.25 * np.cos(angle)
                    sy    = charge["y"] + 0.25 * np.sin(angle)
                    pts   = trace_field_line(
                        charges, sx, sy,
                        frame_x_min, frame_x_max,
                        frame_y_min, frame_y_max,
                        forward=forward,
                    )
                    if len(pts) >= 2:
                        path = VMobject(stroke_color=FIELD_LINE_COLOR, stroke_width=1.5)
                        path.set_points_smoothly(
                            [np.array([p[0], p[1], 0]) for p in pts]
                        )
                        field_line_paths.append(path)

            if field_line_paths:
                self.play(
                    LaggedStart(*[Create(p) for p in field_line_paths], lag_ratio=0.05),
                    run_time=4.0,
                )

        self.wait(2)
