"""C-Folded Perforated V-Fork THz Plasmonic Biosensor: Geometry, GDSII & RCWA.

Generates and verifies the 44 x 44 um Fused Quartz unit cell (80 nm nanogap),
exports a 3 x 3 mm EBL-ready GDSII layout with a blank Quartz reference window,
and runs periodic RCWA electromagnetic simulations with torcwa (0.5 - 3.5 THz).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import gdstk
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.patches import Polygon as MplPolygon
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
import torch
import torcwa

# Reuse Drude gold & Rayleigh-Wood physics from local skill helper
SKILL_SCRIPTS = (
    Path(__file__).resolve().parent.parent
    / ".agents"
    / "skills"
    / "thz-plasmonic-antenna"
    / "scripts"
)
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from thz_physics_tools import drude_gold_eps, fabry_perot_echo, rayleigh_wood_thz  # noqa: E402


# --- Design Constants (matching son_ogrenilenler_ve_tasarim_kararlari.md) ---
PERIOD_UM = 44.0
SUBSTRATE_EPS = 3.81          # Fused Quartz
SUBSTRATE_N = float(np.sqrt(SUBSTRATE_EPS))
SUBSTRATE_THICKNESS_UM = 500.0
AU_THICKNESS_UM = 0.200       # 200 nm Au (on 5 nm Cr adhesion)

GAP_UM = 0.080                # 80 nm nanogap
TIP_WIDTH_UM = 0.300          # 0.30 um flat tip
ARM_WIDTH_UM = 2.20           # >= 2.20 um continuous C-arm width
FOOTPRINT_W_UM = 31.0         # x in [-15.5, +15.5]
FOOTPRINT_H_UM = 35.2         # y in [-17.6, +17.6]

MID_FINGER_X0 = 11.0
MID_FINGER_X1 = 15.5
MID_FINGER_W = 2.60

HOLE_CENTER_X = 7.00
HOLE_CENTER_D = 1.80
HOLE_SIDE_X = 9.55
HOLE_SIDE_Y = 2.40
HOLE_SIDE_D = 1.50


def build_right_wing_geometry() -> Polygon:
    """Build the validated right-half (+x) C-folded perforated V-Fork polygon."""
    x_tip = GAP_UM / 2.0
    half_tip = TIP_WIDTH_UM / 2.0

    # 1. Central triangular V-horn (flare from 80 nm gap tip to x = 11.0 um)
    #    y_shoulder = 6.35 um keeps hole-to-edge margin clean while matching schematic slope.
    y_shoulder = 6.35
    horn = Polygon([
        (x_tip, -half_tip),
        (x_tip, half_tip),
        (MID_FINGER_X0, y_shoulder),
        (MID_FINGER_X0, -y_shoulder),
    ])

    # 2. Middle straight finger (x in [11.0, 15.5], width = 2.60 um)
    half_mid = MID_FINGER_W / 2.0
    mid_finger = Polygon([
        (MID_FINGER_X0 - 0.1, -half_mid),
        (MID_FINGER_X1, -half_mid),
        (MID_FINGER_X1, half_mid),
        (MID_FINGER_X0 - 0.1, half_mid),
    ])

    # 3. C-folded upper and lower arms (centerline buffered with exact 2.20 um width)
    #    Centerline goes from root inside triangle shoulder -> diagonal -> vertical outer bar -> top inward hook.
    half_arm = ARM_WIDTH_UM / 2.0
    x_vert = FOOTPRINT_W_UM / 2.0 - half_arm          # 14.40 um -> outer edge at 15.50 um
    y_top = FOOTPRINT_H_UM / 2.0 - half_arm           # 16.50 um -> top edge at 17.60 um
    x_hook_end = 5.10

    upper_centerline = LineString([
        (9.50, 4.50),
        (x_vert, 13.15),
        (x_vert, y_top),
        (x_hook_end, y_top),
    ])
    upper_arm = upper_centerline.buffer(half_arm, cap_style="flat", join_style="mitre", mitre_limit=3.0)
    lower_arm = affinity.scale(upper_arm, yfact=-1.0, origin=(0.0, 0.0))

    solid_right = unary_union([horn, mid_finger, upper_arm, lower_arm])

    # 4. Subtract 3 circular perforations (64 segments per circle for smooth EBL polygons)
    h_center = Point(HOLE_CENTER_X, 0.0).buffer(HOLE_CENTER_D / 2.0, resolution=32)
    h_top = Point(HOLE_SIDE_X, HOLE_SIDE_Y).buffer(HOLE_SIDE_D / 2.0, resolution=32)
    h_bot = Point(HOLE_SIDE_X, -HOLE_SIDE_Y).buffer(HOLE_SIDE_D / 2.0, resolution=32)
    right_perforated = solid_right.difference(unary_union([h_center, h_top, h_bot]))

    # Clean precision snapping to 1 nm grid for EBL safety
    right_perforated = shapely.set_precision(right_perforated, 1e-3)
    return right_perforated


def build_unit_cell_arms() -> tuple[Polygon, Polygon]:
    """Return symmetric (left_arm, right_arm) Shapely polygons for the unit cell."""
    right_arm = build_right_wing_geometry()
    left_arm = affinity.scale(right_arm, xfact=-1.0, origin=(0.0, 0.0))
    return left_arm, right_arm


def verify_geometry(left_arm: Polygon, right_arm: Polygon) -> dict:
    """Run strict geometric and fabrication-rule verification."""
    assert left_arm.is_valid and right_arm.is_valid, "Invalid Shapely polygon!"
    assert left_arm.geom_type == "Polygon" and right_arm.geom_type == "Polygon", (
        f"Expected single Polygon per arm, got {left_arm.geom_type}, {right_arm.geom_type}"
    )

    gap_measured = left_arm.distance(right_arm)
    minx, miny, maxx, maxy = unary_union([left_arm, right_arm]).bounds

    # Hole-to-hole minimum gold bridge
    c_pt = Point(HOLE_CENTER_X, 0.0)
    s_pt = Point(HOLE_SIDE_X, HOLE_SIDE_Y)
    bridge_c_to_s = c_pt.distance(s_pt) - (HOLE_CENTER_D / 2.0 + HOLE_SIDE_D / 2.0)

    # Check elbow arm thickness along y = 14.5 um and diagonal arm thickness at y = 10.0 um
    diag_slice = right_arm.intersection(LineString([(0, 10.0), (20, 10.0)]))
    horiz_width_y10 = diag_slice.length
    slope_dy_dx = (13.15 - 4.50) / (14.40 - 9.50)
    perp_width_y10 = horiz_width_y10 * slope_dy_dx / np.sqrt(1.0 + slope_dy_dx**2)

    # Check top horizontal arm thickness at x = 9.0 um
    top_slice = right_arm.intersection(LineString([(9.0, 14.0), (9.0, 18.0)]))
    top_arm_width = top_slice.length

    # Estimate current path length from nanogap tip -> horn edge -> diagonal -> vertical -> hook end
    l_horn = np.hypot(MID_FINGER_X0 - GAP_UM / 2.0, 6.35 - TIP_WIDTH_UM / 2.0)
    l_diag = np.hypot(14.40 - 10.15, 13.15 - 5.65)
    l_vert = 16.50 - 13.15
    l_top = 14.40 - 5.10
    l_path_est = l_horn + l_diag + l_vert + l_top

    metrics = {
        "valid_polygons": bool(left_arm.is_valid and right_arm.is_valid),
        "num_interiors_per_arm": len(right_arm.interiors),
        "total_holes": 2 * len(right_arm.interiors),
        "footprint_width_um": round(maxx - minx, 4),
        "footprint_height_um": round(maxy - miny, 4),
        "nanogap_um": round(gap_measured, 4),
        "top_arm_width_um": round(top_arm_width, 4),
        "diagonal_arm_perp_width_um": round(perp_width_y10, 4),
        "hole_to_hole_bridge_um": round(bridge_c_to_s, 4),
        "fill_factor_pct": round(100.0 * (left_arm.area + right_arm.area) / (PERIOD_UM**2), 2),
        "est_c_path_length_um": round(float(l_path_est), 2),
        "rayleigh_wood_thz": round(float(rayleigh_wood_thz(PERIOD_UM, SUBSTRATE_N)), 3),
        "fabry_perot_echo_ps": round(float(fabry_perot_echo(SUBSTRATE_THICKNESS_UM, SUBSTRATE_N)[0]), 3),
        "fabry_perot_fsr_ghz": round(float(fabry_perot_echo(SUBSTRATE_THICKNESS_UM, SUBSTRATE_N)[1]), 2),
    }

    assert abs(metrics["nanogap_um"] - 0.080) < 1e-3, f"Gap mismatch: {metrics['nanogap_um']}"
    assert abs(metrics["footprint_width_um"] - 31.0) < 0.05, f"Width mismatch: {metrics['footprint_width_um']}"
    assert abs(metrics["footprint_height_um"] - 35.2) < 0.05, f"Height mismatch: {metrics['footprint_height_um']}"
    assert metrics["diagonal_arm_perp_width_um"] >= 2.18, f"Arm too narrow: {metrics['diagonal_arm_perp_width_um']}"
    assert metrics["hole_to_hole_bridge_um"] >= 1.82, f"Bridge too narrow: {metrics['hole_to_hole_bridge_um']}"
    return metrics


def _shapely_to_gdstk_polygons(poly: Polygon, layer: int = 1, datatype: int = 0) -> list[gdstk.Polygon]:
    """Convert a Shapely Polygon with holes into hole-free GDSII boundary polygons."""
    # gdstk.boolean cleanly punches interior holes into standard GDSII keyholes/polygons
    outer = gdstk.Polygon(list(poly.exterior.coords)[:-1], layer=layer, datatype=datatype)
    holes = [
        gdstk.Polygon(list(interior.coords)[:-1], layer=layer, datatype=datatype)
        for interior in poly.interiors
    ]
    if not holes:
        return [outer]
    return gdstk.boolean(outer, holes, "not", layer=layer, datatype=datatype)


def _alignment_cross(cx: float, cy: float, span: float = 200.0, width: float = 10.0, layer: int = 2) -> list[gdstk.Polygon]:
    """Create EBL alignment cross at (cx, cy)."""
    h_bar = gdstk.rectangle((cx - span / 2, cy - width / 2), (cx + span / 2, cy + width / 2), layer=layer)
    v_bar = gdstk.rectangle((cx - width / 2, cy - span / 2), (cx + width / 2, cy + span / 2), layer=layer)
    return gdstk.boolean(h_bar, v_bar, "or", layer=layer)


def export_gds(left_arm: Polygon, right_arm: Polygon, gds_path: Path) -> dict:
    """Export unit cell, 3x3 mm EBL array (68x68), alignment markers, and blank Quartz ref."""
    lib = gdstk.Library(name="LIVRERI_C_VFORK_44UM", unit=1e-6, precision=1e-9)

    unit_cell = lib.new_cell("UNIT_CELL_44UM")
    for arm in (left_arm, right_arm):
        for gpoly in _shapely_to_gdstk_polygons(arm, layer=1, datatype=0):
            unit_cell.add(gpoly)
    # Layer 10: unit cell boundary visual guide (non-exposed frame)
    unit_cell.add(gdstk.rectangle((-PERIOD_UM / 2, -PERIOD_UM / 2), (PERIOD_UM / 2, PERIOD_UM / 2), layer=10, datatype=0))

    # 3x3 mm array: 68 x 68 = 2992 x 2992 um (4624 antennas), centered at (0, 0)
    n_cells = 68
    array_span = n_cells * PERIOD_UM
    array_cell = lib.new_cell("ARRAY_3X3MM_68X68")
    origin_offset = -((n_cells - 1) * PERIOD_UM) / 2.0
    ref_grid = gdstk.Reference(
        unit_cell,
        origin=(origin_offset, origin_offset),
        columns=n_cells,
        rows=n_cells,
        spacing=(PERIOD_UM, PERIOD_UM),
    )
    array_cell.add(ref_grid)

    # Blank Fused Quartz reference window (same 2992 x 2992 um footprint, keepout Layer 11)
    ref_cell = lib.new_cell("BLANK_QUARTZ_REF_3X3MM")
    half_arr = array_span / 2.0
    frame_w = 20.0
    outer_box = gdstk.rectangle((-half_arr - frame_w, -half_arr - frame_w), (half_arr + frame_w, half_arr + frame_w), layer=1, datatype=0)
    inner_win = gdstk.rectangle((-half_arr, -half_arr), (half_arr, half_arr), layer=1, datatype=0)
    for p in gdstk.boolean(outer_box, inner_win, "not", layer=1, datatype=0):
        ref_cell.add(p)
    ref_cell.add(gdstk.rectangle((-half_arr, -half_arr), (half_arr, half_arr), layer=11, datatype=0))

    # Top-level EBL die combining active array + 4 alignment crosses + blank Quartz ref (+5000 um X offset)
    top_cell = lib.new_cell("TOP_POLIFAB_EBL_CHIP")
    top_cell.add(gdstk.Reference(array_cell, origin=(0.0, 0.0)))
    top_cell.add(gdstk.Reference(ref_cell, origin=(5000.0, 0.0)))

    for mx in (-1800.0, 1800.0, 3200.0, 6800.0):
        for my in (-1800.0, 1800.0):
            for cross_poly in _alignment_cross(mx, my, span=200.0, width=12.0, layer=2):
                top_cell.add(cross_poly)

    lib.write_gds(str(gds_path))
    return {
        "gds_file": str(gds_path),
        "gds_size_kb": round(gds_path.stat().st_size / 1024.0, 2),
        "array_grid": f"{n_cells}x{n_cells}",
        "total_antennas": n_cells * n_cells,
        "array_size_um": round(array_span, 2),
        "blank_ref_center_um": [5000.0, 0.0],
        "layers": {"1/0": "Au Antenna + Ref Frame", "2/0": "EBL Alignment Marks", "10/0": "Unit Cell Guide", "11/0": "Blank Quartz Keepout"},
    }


def _plot_polygon_with_holes(ax, poly: Polygon, **kwargs):
    """Plot Shapely Polygon with exterior + interior rings on matplotlib Axes."""
    ext = np.asarray(poly.exterior.coords)
    ax.add_patch(MplPolygon(ext, closed=True, **kwargs))
    for interior in poly.interiors:
        hole = np.asarray(interior.coords)
        ax.add_patch(MplPolygon(hole, closed=True, facecolor="#EDF4FA", edgecolor="#5A460C", linewidth=1.0))


def save_geometry_verification_plot(left_arm: Polygon, right_arm: Polygon, metrics: dict, out_png: Path) -> None:
    """Create 3-panel verification plot of the reconstructed Shapely/GDSII geometry."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # Panel A: Full 44x44 um unit cell
    ax = axes[0]
    ax.set_facecolor("#EDF4FA")
    for arm in (left_arm, right_arm):
        _plot_polygon_with_holes(ax, arm, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=1.2)
    half_p = PERIOD_UM / 2.0
    ax.plot([-half_p, half_p, half_p, -half_p, -half_p], [-half_p, -half_p, half_p, half_p, -half_p], "k--", lw=1.2)
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(
        f"A) Doğrulanmış Birim Hücre (44 × 44 µm)\n"
        f"Kaplama: {metrics['footprint_width_um']} × {metrics['footprint_height_um']} µm | Doluluk: %{metrics['fill_factor_pct']}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle=":")

    # Panel B: 80 nm nanogap zoom
    ax = axes[1]
    ax.set_facecolor("#EDF4FA")
    for arm in (left_arm, right_arm):
        _plot_polygon_with_holes(ax, arm, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=1.4)
    ax.annotate("", xy=(-0.04, 0.0), xytext=(0.04, 0.0), arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8))
    ax.text(0.0, 0.22, f"Gap = {metrics['nanogap_um']*1000:.0f} nm\nUç = 0.30 µm", color="crimson", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.7, 0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("B) Merkezi 80 nm Nanogap Yakınlaştırması", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle=":")

    # Panel C: 3x3 periodic preview
    ax = axes[2]
    ax.set_facecolor("#EDF4FA")
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            dx, dy = ix * PERIOD_UM, iy * PERIOD_UM
            for arm in (left_arm, right_arm):
                shifted = affinity.translate(arm, xoff=dx, yoff=dy)
                _plot_polygon_with_holes(ax, shifted, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=0.7)
    ax.set_xlim(-68, 68)
    ax.set_ylim(-68, 68)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(
        f"C) 3 × 3 Periyodik Dizilim Önizlemesi\n"
        f"f_Wood = {metrics['rayleigh_wood_thz']} THz | Köprü = {metrics['hole_to_hole_bridge_um']} µm",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle=":")

    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def rasterize_antenna_mask(
    left_arm: Polygon,
    right_arm: Polygon,
    nx: int = 880,
    ny: int = 880,
) -> np.ndarray:
    """Rasterize the 2D antenna footprint onto an (nx, ny) boolean grid over [-22, +22] um.

    880 x 880 over 44 um gives exactly 50 nm/pixel, cleanly resolving the 80 nm gap
    and symmetric left/right tips without sub-pixel offset bias.
    """
    xs = np.linspace(-PERIOD_UM / 2.0, PERIOD_UM / 2.0, nx, endpoint=False) + (PERIOD_UM / nx) * 0.5
    ys = np.linspace(-PERIOD_UM / 2.0, PERIOD_UM / 2.0, ny, endpoint=False) + (PERIOD_UM / ny) * 0.5
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    pts = shapely.points(X.ravel(), Y.ravel())
    union_poly = unary_union([left_arm, right_arm])
    shapely.prepare(union_poly)
    mask = shapely.contains(union_poly, pts).reshape(nx, ny)
    return mask


def run_torcwa_point(
    freq_thz: float,
    metal_mask_t: torch.Tensor,
    order: list[int],
    n_analyte: float = 1.0,
    analyte_thickness_um: float = 0.0,
    pol: str = "x",
) -> tuple[float, float, float]:
    """Solve single frequency point via torcwa RCWA with Drude Au on semi-infinite Quartz."""
    lam_um = 299.792458 / freq_thz
    eps_au = complex(drude_gold_eps(np.array([freq_thz]))[0])
    eps_bg = complex(n_analyte**2)

    eps_layer = torch.where(
        metal_mask_t,
        torch.tensor(eps_au, dtype=torch.complex128),
        torch.tensor(eps_bg, dtype=torch.complex128),
    )

    sim = torcwa.rcwa(
        freq=1.0 / lam_um,
        order=order,
        L=[PERIOD_UM, PERIOD_UM],
        dtype=torch.complex128,
        device=torch.device("cpu"),
        stable_eig_grad=False,
        avoid_Pinv_instability=True,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=SUBSTRATE_EPS)
    sim.set_incident_angle(0.0, 0.0)

    # Optional analyte dielectric overlayer above the Au nanostructure
    if analyte_thickness_um > 0.0 and n_analyte > 1.0:
        sim.add_layer(thickness=analyte_thickness_um, eps=eps_bg)

    sim.add_layer(thickness=AU_THICKNESS_UM, eps=eps_layer)
    sim.solve_global_smatrix()

    amp = [1.0, 0.0] if pol == "x" else [0.0, 1.0]
    pol_key = "xx" if pol == "x" else "yy"
    sim.source_planewave(amplitude=amp, direction="forward")
    t00 = sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization=pol_key)
    r00 = sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization=pol_key)

    T = float(torch.abs(t00) ** 2)
    R = float(torch.abs(r00) ** 2)
    A = max(0.0, 1.0 - T - R)
    return T, R, A


def main() -> None:
    parser = argparse.ArgumentParser(description="Livreri C-VFork GDSII + torcwa RCWA pipeline")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--gds-only", action="store_true", help="Run only geometry verification & GDSII export")
    parser.add_argument("--order", type=int, default=9, help="Fourier truncation order [N, N]")
    parser.add_argument("--grid", type=int, default=880, help="Raster grid size (880 -> 50 nm/px)")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Geometry verification + GDSII
    left_arm, right_arm = build_unit_cell_arms()
    metrics = verify_geometry(left_arm, right_arm)
    gds_info = export_gds(left_arm, right_arm, out_dir / "c_vfork_44um_polifab_3x3mm.gds")
    save_geometry_verification_plot(left_arm, right_arm, metrics, out_dir / "c_vfork_unit_cell_verified.png")

    mask_np = rasterize_antenna_mask(left_arm, right_arm, nx=args.grid, ny=args.grid)
    gap_slice = mask_np[args.grid // 2 - 5 : args.grid // 2 + 6, args.grid // 2]
    # Count central air pixels at y=0
    center_air_px = int(np.sum(~mask_np[:, args.grid // 2][args.grid // 2 - 10 : args.grid // 2 + 10]))
    metrics["raster_grid"] = f"{args.grid}x{args.grid}"
    metrics["raster_pixel_nm"] = round(PERIOD_UM * 1000.0 / args.grid, 1)
    metrics["raster_gap_pixels_at_y0"] = int(np.sum(~mask_np[args.grid // 2 - 2 : args.grid // 2 + 2, args.grid // 2]))
    metrics["raster_metal_fraction_pct"] = round(100.0 * float(mask_np.mean()), 2)

    print("GEOMETRY_METRICS:", json.dumps(metrics, indent=2))
    print("GDS_INFO:", json.dumps(gds_info, indent=2))

    if args.gds_only:
        return

    # 2. Periodic RCWA Sweep (0.50 -> 3.40 THz at 0.10 THz step + fine zoom near resonance)
    metal_mask_t = torch.tensor(mask_np, dtype=torch.bool)
    freqs_coarse = np.round(np.arange(0.50, 3.45, 0.10), 3)
    freqs_fine = np.array([0.95, 1.05, 1.08, 1.12, 1.15, 1.18, 1.22, 1.25, 1.35])
    freqs = np.unique(np.concatenate([freqs_coarse, freqs_fine]))
    order = [args.order, args.order]

    # Bare Quartz Fresnel transmission reference (no metal): T_ref = 0.89601
    t_bare_quartz = 4.0 * 1.0 * SUBSTRATE_N / ((1.0 + SUBSTRATE_N) ** 2)

    rows = []
    t_start = time.perf_counter()
    print(f"\nRunning torcwa RCWA sweep: {len(freqs)} frequencies, order={order}, grid={args.grid}x{args.grid}...")
    for idx, f in enumerate(freqs):
        t_air, r_air, a_air = run_torcwa_point(float(f), metal_mask_t, order=order, n_analyte=1.0, analyte_thickness_um=0.0, pol="x")
        t_ana, r_ana, a_ana = run_torcwa_point(float(f), metal_mask_t, order=order, n_analyte=1.45, analyte_thickness_um=1.0, pol="x")
        # Fast Ey cross-check at [7,7] order to verify polarization selectivity
        t_ey, r_ey, a_ey = run_torcwa_point(float(f), metal_mask_t, order=[7, 7], n_analyte=1.0, analyte_thickness_um=0.0, pol="y")
        rows.append({
            "freq_thz": float(f),
            "T_air_Ex": t_air,
            "R_air_Ex": r_air,
            "A_air_Ex": a_air,
            "T_norm_air_Ex": t_air / t_bare_quartz,
            "T_analyte145_Ex": t_ana,
            "R_analyte145_Ex": r_ana,
            "A_analyte145_Ex": a_ana,
            "T_norm_analyte145_Ex": t_ana / t_bare_quartz,
            "T_air_Ey_ord7": t_ey,
            "R_air_Ey_ord7": r_ey,
        })
        if (idx + 1) % 8 == 0 or idx == len(freqs) - 1:
            elapsed = time.perf_counter() - t_start
            print(f"  [{idx+1}/{len(freqs)}] f={f:.2f} THz | T_air(Ex)={t_air:.4f}, T_ana(Ex)={t_ana:.4f}, T_air(Ey)={t_ey:.4f} | elapsed={elapsed:.1f}s")

    # Identify primary resonance minimum (transmission dip)
    t_air_arr = np.array([r["T_air_Ex"] for r in rows])
    t_ana_arr = np.array([r["T_analyte145_Ex"] for r in rows])
    t_ey_arr = np.array([r["T_air_Ey_ord7"] for r in rows])
    i_min_air = int(np.argmin(t_air_arr))
    i_min_ana = int(np.argmin(t_ana_arr))
    f_res_air = float(freqs[i_min_air])
    f_res_ana = float(freqs[i_min_ana])

    # Estimate FWHM and Q factor cleanly from half-depth baseline on Ex air curve
    t_max_local = float(np.max(t_air_arr[: min(len(t_air_arr), i_min_air + 15)]))
    t_half = 0.5 * (t_max_local + float(t_air_arr[i_min_air]))
    f_left = float(freqs[0])
    for k in range(i_min_air, 0, -1):
        if t_air_arr[k - 1] >= t_half >= t_air_arr[k]:
            frac = (t_half - t_air_arr[k]) / max(1e-9, t_air_arr[k - 1] - t_air_arr[k])
            f_left = float(freqs[k] - frac * (freqs[k] - freqs[k - 1]))
            break
    f_right = float(freqs[-1])
    for k in range(i_min_air, len(freqs) - 1):
        if t_air_arr[k] <= t_half <= t_air_arr[k + 1]:
            frac = (t_half - t_air_arr[k]) / max(1e-9, t_air_arr[k + 1] - t_air_arr[k])
            f_right = float(freqs[k] + frac * (freqs[k + 1] - freqs[k]))
            break
    fwhm_thz = max(0.01, f_right - f_left)
    q_rcwa_est = f_res_air / fwhm_thz

    # Convergence check at primary air resonance frequency across orders [7, 9, 11]
    conv = {}
    for ord_test in (7, 9, 11):
        tc, rc, ac = run_torcwa_point(f_res_air, metal_mask_t, order=[ord_test, ord_test], n_analyte=1.0, pol="x")
        conv[f"order_{ord_test}"] = {"T": round(tc, 4), "R": round(rc, 4), "A": round(ac, 4)}

    # Save CSV
    csv_path = out_dir / "c_vfork_torcwa_spectrum.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save spectrum PNG
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.8, 7.8), sharex=True, constrained_layout=True)
    ax1.plot(freqs, t_air_arr, "o-", ms=3.8, lw=2.1, color="#1B4F72", label="Çıplak Sensör $E_x$ (Hava, n=1.0, ord=[9,9])")
    ax1.plot(freqs, t_ana_arr, "s--", ms=3.6, lw=2.0, color="#B03A2E", label="Analit Kaplı $E_x$ (1.0 µm, n=1.45, ord=[9,9])")
    ax1.plot(freqs, t_ey_arr, "^:", ms=3.2, lw=1.6, color="#7D6608", label="Çapraz Polarizasyon $E_y$ (Hava, ord=[7,7])")
    ax1.axhline(t_bare_quartz, color="gray", ls=":", lw=1.2, label=f"Boş Fused Quartz Referans (T={t_bare_quartz:.3f})")
    ax1.axvline(f_res_air, color="#1B4F72", ls="-.", alpha=0.55, lw=1.1)
    ax1.axvline(f_res_ana, color="#B03A2E", ls="-.", alpha=0.55, lw=1.1)
    ax1.annotate(
        f"$E_x$ Dip (Hava): {f_res_air:.2f} THz\nT={t_air_arr[i_min_air]:.3f} | Q_est≈{q_rcwa_est:.1f}",
        xy=(f_res_air, t_air_arr[i_min_air]),
        xytext=(f_res_air + 0.18, min(0.85, t_air_arr[i_min_air] + 0.14)),
        arrowprops=dict(arrowstyle="->", color="#1B4F72"),
        fontsize=9.2,
        fontweight="bold",
        color="#1B4F72",
    )
    ax1.annotate(
        f"$E_x$ Dip (n=1.45): {f_res_ana:.2f} THz\nΔf = {1000*(f_res_ana-f_res_air):.0f} GHz",
        xy=(f_res_ana, t_ana_arr[i_min_ana]),
        xytext=(max(0.55, f_res_ana - 0.50), min(0.85, t_ana_arr[i_min_ana] + 0.30)),
        arrowprops=dict(arrowstyle="->", color="#B03A2E"),
        fontsize=9.2,
        fontweight="bold",
        color="#B03A2E",
    )
    ax1.set_ylabel("Sıfırıncı Derece Geçirgenlik $T_{00}$")
    ax1.set_title(
        f"C-Katlı V-Fork (44 µm Fused Quartz, 200 nm Drude Au) — torcwa RCWA Ön Taraması (Order [{args.order},{args.order}])",
        fontsize=11.3,
        fontweight="bold",
    )
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.8)

    r_air_arr = np.array([r["R_air_Ex"] for r in rows])
    a_air_arr = np.array([r["A_air_Ex"] for r in rows])
    ax2.plot(freqs, r_air_arr, "o-", ms=3.0, lw=1.8, color="#117864", label="Yansıma $R_{00}$ ($E_x$, Hava)")
    ax2.plot(freqs, a_air_arr, "^-", ms=3.0, lw=1.8, color="#7D3C98", label="Soğurma $A = 1 - T_{00} - R_{00}$ ($E_x$, Hava)")
    ax2.set_xlabel("Frekans (THz)")
    ax2.set_ylabel("Yansıma $R_{00}$ / Soğurma $A$")
    ax2.set_xlim(0.50, 3.45)
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)

    fig.savefig(out_dir / "c_vfork_torcwa_spectrum.png", dpi=220)
    plt.close(fig)

    summary = {
        "metrics": metrics,
        "gds": gds_info,
        "rcwa": {
            "order": order,
            "grid": args.grid,
            "freq_range_thz": [float(freqs[0]), float(freqs[-1])],
            "num_points": len(freqs),
            "bare_quartz_T": round(t_bare_quartz, 4),
            "f_res_air_thz": f_res_air,
            "T_min_air": round(float(t_air_arr[i_min_air]), 4),
            "fwhm_est_thz": round(fwhm_thz, 3),
            "Q_rcwa_est": round(q_rcwa_est, 2),
            "f_res_analyte_145_thz": f_res_ana,
            "T_min_analyte_145": round(float(t_ana_arr[i_min_ana]), 4),
            "delta_f_ghz": round(1000.0 * (f_res_ana - f_res_air), 1),
            "sensitivity_ghz_per_riu": round(1000.0 * (f_res_ana - f_res_air) / 0.45, 1),
            "convergence_at_f_res_air": conv,
            "runtime_sec": round(time.perf_counter() - t_start, 1),
        },
    }
    with open(out_dir / "c_vfork_results_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("\nSUMMARY:", json.dumps(summary["rcwa"], indent=2))


if __name__ == "__main__":
    main()
