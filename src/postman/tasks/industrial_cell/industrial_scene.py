"""Richly textured, multi-light industrial factory workcell for Luna 680 in mjlab."""

from __future__ import annotations

import mujoco
import numpy as np
from mjlab.entity import EntityCfg

from .textures import ensure_industrial_textures

BAY_HALF_X = 4.20
BAY_HALF_Y = 3.40
WORKSTATION_FRONT_X = 3.36
WORKSTATION_TOP_Z = 0.83
WORKSTATION_CENTER_X = 3.84
WORKSTATION_HALF_X = 0.48
WORKSTATION_HALF_Y = 0.86

TOTE_HALF_X = 0.105
TOTE_HALF_Y = 0.205
TOTE_HALF_Z = 0.052
TOTE_CENTER_Z = WORKSTATION_TOP_Z + TOTE_HALF_Z
TOTE_POCKET_Y = 0.105

BOLLARD_RADIUS = 0.12
BOLLARD_HALF_Z = 0.55

GANTRY_HALF_X = 0.13
GANTRY_HALF_Y = 1.15
GANTRY_HALF_Z = 0.11

CORRIDOR_HALF_Y = 1.15
BASE_STOP_X = 3.24

TOTE_FREEJOINT = "tote_free"


def _add_texture_2d(spec: mujoco.MjSpec, name: str, path: str) -> None:
    tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D)
    tex.file = path


def _add_mat(
    spec: mujoco.MjSpec,
    name: str,
    *,
    rgba: list[float],
    specular: float = 0.4,
    shininess: float = 0.5,
    metallic: float = 0.0,
    roughness: float = 0.5,
    reflectance: float = 0.0,
    emission: float = 0.0,
    texture: str | None = None,
    texrepeat: list[float] | None = None,
    texuniform: bool = False,
) -> None:
    mat = spec.add_material(
        name=name,
        rgba=rgba,
        specular=specular,
        shininess=shininess,
        reflectance=reflectance,
        emission=emission,
    )
    mat.metallic = metallic
    mat.roughness = roughness
    mat.texuniform = texuniform
    if texrepeat is not None:
        mat.texrepeat = texrepeat
    if texture is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture


def apply_industrial_scene_spec(spec: mujoco.MjSpec) -> None:
    """Configure global MuJoCo rendering quality, skybox, floor reflection, and lights."""
    tex_paths = ensure_industrial_textures()
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 4
    spec.visual.headlight.ambient = [0.24, 0.25, 0.28]
    spec.visual.headlight.diffuse = [0.42, 0.43, 0.46]
    spec.visual.headlight.specular = [0.18, 0.18, 0.20]
    spec.visual.rgba.haze = [0.15, 0.18, 0.22, 1.0]
    spec.visual.rgba.fog = [0.14, 0.16, 0.20, 1.0]

    # Indoor industrial ceiling atmosphere (replaces any dark exterior void)
    sky = spec.add_texture(
        name="ind_skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=256,
        rgb1=[0.22, 0.25, 0.30],
        rgb2=[0.11, 0.13, 0.17],
    )
    assert sky is not None

    _add_texture_2d(spec, "epoxy_concrete_tex", str(tex_paths["epoxy_concrete"]))
    try:
        gmat = spec.material("groundplane")
        gmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "epoxy_concrete_tex"
        gmat.texuniform = True
        gmat.texrepeat = [1.05, 1.05]
        gmat.rgba = [0.92, 0.94, 0.96, 1.0]
        gmat.specular = 0.50
        gmat.shininess = 0.65
        gmat.roughness = 0.28
        gmat.reflectance = 0.16
    except KeyError:
        pass

    # Retune TerrainEntity's default 'sun' so directional overhead hall lighting
    # illuminates all parallel bays crisply without sitting at z=1.5m.
    try:
        sun = spec.light("sun")
        sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        sun.pos = [1.5, -2.5, 6.0]
        sun.dir = [-0.22, 0.35, -1.0]
        sun.diffuse = [0.72, 0.75, 0.80]
        sun.ambient = [0.16, 0.18, 0.21]
        sun.specular = [0.45, 0.47, 0.50]
        sun.castshadow = True
    except KeyError:
        pass

    # Secondary warm architectural rim light across the entire hall
    spec.worldbody.add_light(
        name="hall_rim_dir",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-2.0, 2.8, 5.2],
        dir=[0.35, -0.45, -1.0],
        diffuse=[0.42, 0.40, 0.38],
        specular=[0.28, 0.26, 0.24],
        castshadow=False,
    )


def _lookat_xyaxes(eye: list[float], target: list[float]) -> list[float]:
    """Compute MuJoCo camera xyaxes [rx, ry, rz, ux, uy, uz] looking from eye to target."""
    fwd = np.array(target, dtype=np.float64) - np.array(eye, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return [*right.tolist(), *up.tolist()]


def _add_visual_box(
    body: mujoco.MjsBody,
    name: str,
    pos: list[float],
    size: list[float],
    material: str,
    euler: list[float] | None = None,
) -> None:
    kwargs: dict = {
        "name": name,
        "type": mujoco.mjtGeom.mjGEOM_BOX,
        "pos": pos,
        "size": size,
        "mass": 1e-6,
        "material": material,
        "contype": 0,
        "conaffinity": 0,
        "group": 1,
    }
    if euler is not None:
        kwargs["euler"] = euler
    body.add_geom(**kwargs)


def _add_visual_cyl(
    body: mujoco.MjsBody,
    name: str,
    pos: list[float],
    size: list[float],
    material: str,
    euler: list[float] | None = None,
) -> None:
    kwargs: dict = {
        "name": name,
        "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "pos": pos,
        "size": size,
        "mass": 1e-6,
        "material": material,
        "contype": 0,
        "conaffinity": 0,
        "group": 1,
    }
    if euler is not None:
        kwargs["euler"] = euler
    body.add_geom(**kwargs)


def _add_pallet_rack(
    body: mujoco.MjsBody,
    prefix: str,
    x_center: float,
    y_center: float,
) -> None:
    """Add a 3-tier industrial pallet rack loaded with wooden Euro-pallets and KLT totes."""
    half_len, half_dep, h_max = 1.45, 0.42, 2.85
    for sx in (-half_len, 0.0, half_len):
        for sy in (-half_dep, half_dep):
            _add_visual_box(
                body,
                f"{prefix}_up_{sx:.1f}_{sy:.1f}",
                [x_center + sx, y_center + sy, h_max * 0.5],
                [0.045, 0.045, h_max * 0.5],
                "rack_blue",
            )
    for tier, z_beam in enumerate((0.22, 1.15, 2.10)):
        for sy in (-half_dep, half_dep):
            _add_visual_box(
                body,
                f"{prefix}_beam_{tier}_{sy:.1f}",
                [x_center, y_center + sy, z_beam],
                [half_len + 0.03, 0.035, 0.05],
                "rack_orange",
            )
        # Decking & two loaded Euro-pallets per tier
        for p_idx, px in enumerate((x_center - 0.72, x_center + 0.72)):
            _add_visual_box(
                body,
                f"{prefix}_pal_{tier}_{p_idx}",
                [px, y_center, z_beam + 0.08],
                [0.52, 0.36, 0.055],
                "euro_wood",
            )
            if tier == 0:
                _add_visual_box(
                    body,
                    f"{prefix}_crate_{tier}_{p_idx}",
                    [px, y_center, z_beam + 0.36],
                    [0.44, 0.30, 0.22],
                    "dark_steel",
                )
            else:
                for t_idx, tx in enumerate((-0.24, 0.24)):
                    _add_visual_box(
                        body,
                        f"{prefix}_klt_{tier}_{p_idx}_{t_idx}",
                        [px + tx, y_center, z_beam + 0.25],
                        [0.18, 0.24, 0.12],
                        "klt_blue_mat" if (tier + t_idx) % 2 == 0 else "rack_grey_tote",
                    )


def get_workcell_spec() -> mujoco.MjSpec:
    """Build the architectural industrial workcell entity (floor lines, racks, conveyor, table)."""
    tex_paths = ensure_industrial_textures()
    spec = mujoco.MjSpec()
    for tex_key in ("hazard_chevron", "corrugated_wall", "conveyor_rollers", "klt_tote_blue"):
        _add_texture_2d(spec, f"{tex_key}_tex", str(tex_paths[tex_key]))
    if "metal0" in tex_paths:
        _add_texture_2d(spec, "metal0_tex", str(tex_paths["metal0"]))
    if "metal2" in tex_paths:
        _add_texture_2d(spec, "metal2_tex", str(tex_paths["metal2"]))
    if "wood0" in tex_paths:
        _add_texture_2d(spec, "wood0_tex", str(tex_paths["wood0"]))

    _add_mat(
        spec,
        "brushed_steel",
        rgba=[0.78, 0.81, 0.85, 1.0],
        specular=0.68,
        shininess=0.72,
        metallic=0.65,
        roughness=0.28,
        texture="metal0_tex" if "metal0" in tex_paths else None,
        texrepeat=[2.0, 2.0],
    )
    _add_mat(
        spec,
        "structural_steel",
        rgba=[0.30, 0.34, 0.40, 1.0],
        specular=0.50,
        shininess=0.58,
        metallic=0.60,
        roughness=0.40,
        texture="metal2_tex" if "metal2" in tex_paths else None,
        texrepeat=[2.0, 2.0],
    )
    _add_mat(
        spec,
        "dark_steel",
        rgba=[0.16, 0.18, 0.22, 1.0],
        specular=0.42,
        shininess=0.52,
        metallic=0.50,
        roughness=0.45,
    )
    _add_mat(
        spec,
        "safety_yellow",
        rgba=[0.95, 0.72, 0.08, 1.0],
        specular=0.45,
        shininess=0.55,
        metallic=0.05,
        roughness=0.35,
    )
    _add_mat(
        spec,
        "lane_white",
        rgba=[0.88, 0.90, 0.92, 1.0],
        specular=0.25,
        shininess=0.35,
        roughness=0.45,
    )
    _add_mat(
        spec,
        "rack_blue",
        rgba=[0.12, 0.30, 0.62, 1.0],
        specular=0.42,
        shininess=0.50,
        metallic=0.25,
        roughness=0.42,
    )
    _add_mat(
        spec,
        "rack_orange",
        rgba=[0.90, 0.38, 0.08, 1.0],
        specular=0.42,
        shininess=0.50,
        metallic=0.20,
        roughness=0.42,
    )
    _add_mat(
        spec,
        "rack_grey_tote",
        rgba=[0.42, 0.46, 0.52, 1.0],
        specular=0.32,
        shininess=0.40,
        roughness=0.55,
    )
    _add_mat(
        spec,
        "klt_blue_mat",
        rgba=[1.0, 1.0, 1.0, 1.0],
        specular=0.38,
        shininess=0.48,
        roughness=0.40,
        texture="klt_tote_blue_tex",
    )
    _add_mat(
        spec,
        "euro_wood",
        rgba=[0.85, 0.72, 0.54, 1.0],
        specular=0.12,
        shininess=0.18,
        roughness=0.80,
        texture="wood0_tex" if "wood0" in tex_paths else None,
        texrepeat=[2.0, 2.0],
    )
    _add_mat(
        spec,
        "wall_cladding",
        rgba=[0.96, 0.97, 0.99, 1.0],
        specular=0.22,
        shininess=0.30,
        roughness=0.65,
        texture="corrugated_wall_tex",
        texrepeat=[4.0, 1.0],
    )
    _add_mat(
        spec,
        "rollers_mat",
        rgba=[0.95, 0.97, 1.0, 1.0],
        specular=0.72,
        shininess=0.75,
        metallic=0.72,
        roughness=0.24,
        texture="conveyor_rollers_tex",
        texrepeat=[1.0, 2.0],
    )
    _add_mat(
        spec,
        "hazard_stripe_mat",
        rgba=[1.0, 1.0, 1.0, 1.0],
        specular=0.30,
        shininess=0.40,
        roughness=0.45,
        texture="hazard_chevron_tex",
        texrepeat=[4.0, 1.0],
    )
    _add_mat(
        spec,
        "led_panel_glow",
        rgba=[0.96, 0.98, 1.0, 1.0],
        specular=0.1,
        shininess=0.1,
        emission=1.8,
    )
    _add_mat(
        spec,
        "andon_amber",
        rgba=[0.98, 0.65, 0.08, 1.0],
        emission=1.2,
    )
    _add_mat(
        spec,
        "andon_green",
        rgba=[0.10, 0.92, 0.45, 1.0],
        emission=1.4,
    )
    _add_mat(
        spec,
        "plc_screen",
        rgba=[0.12, 0.45, 0.68, 1.0],
        specular=0.7,
        shininess=0.8,
        emission=0.45,
    )

    body = spec.worldbody.add_body(name="workcell_root")

    # 1. Painted AGV Corridor Lane Stripes + Center Dash + Transfer Zone Floor Border (z=0.002)
    for sy in (-1.05, 1.05):
        _add_visual_box(
            body, f"lane_edge_{sy:.1f}", [1.85, sy, 0.002], [2.45, 0.045, 0.002], "safety_yellow"
        )
    for dash_i, dx in enumerate((-0.2, 0.35, 0.9, 1.45, 2.0, 2.55, 3.0)):
        _add_visual_box(
            body, f"lane_dash_{dash_i}", [dx, 0.0, 0.002], [0.16, 0.025, 0.002], "lane_white"
        )
    _add_visual_box(
        body, "gantry_floor_band", [2.38, 0.0, 0.0018], [0.20, 1.02, 0.0018], "safety_yellow"
    )
    _add_visual_box(
        body, "gantry_floor_inner", [2.38, 0.0, 0.0021], [0.15, 0.98, 0.0020], "dark_steel"
    )
    # Receiving bay & workstation staging floor pads
    _add_visual_box(
        body, "start_pad_border", [0.0, 0.0, 0.0018], [0.46, 0.46, 0.0018], "safety_yellow"
    )
    _add_visual_box(body, "start_pad_inner", [0.0, 0.0, 0.0022], [0.40, 0.40, 0.0020], "dark_steel")

    # 2. Perimeter Steel H-Columns, Back & Side Wall Cladding, Guardrails, & Roof Trusses
    _add_visual_box(body, "front_bay_wall", [5.20, 0.0, 2.00], [0.08, 3.35, 2.00], "wall_cladding")
    _add_visual_box(body, "front_dado_curb", [5.10, 0.0, 0.55], [0.02, 3.25, 0.55], "dark_steel")
    _add_visual_box(
        body, "front_safety_stripe", [5.08, 0.0, 1.12], [0.015, 3.25, 0.045], "safety_yellow"
    )
    _add_visual_box(
        body, "front_clerestory", [5.09, 0.0, 2.95], [0.02, 2.65, 0.28], "led_panel_glow"
    )
    for fp_y in (-2.4, -0.8, 0.8, 2.4):
        _add_visual_box(
            body,
            f"front_pilaster_{fp_y:.1f}",
            [5.07, fp_y, 2.00],
            [0.05, 0.06, 2.00],
            "structural_steel",
        )
    _add_visual_box(body, "left_bay_wall", [1.80, 3.25, 2.00], [3.40, 0.08, 2.00], "wall_cladding")
    _add_visual_box(body, "left_kick_curb", [1.80, 3.16, 0.10], [3.35, 0.06, 0.10], "safety_yellow")
    # Right bay equipment backdrop wall (keeps side-views framed cleanly with factory architecture)
    _add_visual_box(
        body, "right_bay_wall", [1.80, -3.25, 1.65], [3.40, 0.08, 1.65], "wall_cladding"
    )
    _add_visual_box(
        body, "right_kick_curb", [1.80, -3.16, 0.10], [3.35, 0.06, 0.10], "safety_yellow"
    )
    for cx in (-1.2, 1.6, 4.9):
        for cy in (-3.05, 3.05):
            _add_visual_box(
                body,
                f"col_{cx:.1f}_{cy:.1f}",
                [cx, cy, 1.95],
                [0.11, 0.11, 1.95],
                "structural_steel",
            )
            _add_visual_box(
                body,
                f"col_boot_{cx:.1f}_{cy:.1f}",
                [cx, cy, 0.25],
                [0.135, 0.135, 0.25],
                "safety_yellow",
            )
    # Open overhead roof steel trusses + high-bay LED fixtures (z = 3.72..3.95m)
    for tx in (-0.8, 1.3, 3.4):
        _add_visual_box(
            body, f"roof_chord_hi_{tx:.1f}", [tx, 0.0, 3.92], [0.08, 3.10, 0.08], "structural_steel"
        )
        _add_visual_box(
            body, f"roof_chord_lo_{tx:.1f}", [tx, 0.0, 3.68], [0.06, 3.10, 0.05], "structural_steel"
        )
        for ly in (-1.45, 1.45):
            _add_visual_box(
                body,
                f"lum_housing_{tx:.1f}_{ly:.1f}",
                [tx, ly, 3.62],
                [0.38, 0.16, 0.04],
                "dark_steel",
            )
            _add_visual_box(
                body,
                f"lum_led_{tx:.1f}_{ly:.1f}",
                [tx, ly, 3.575],
                [0.34, 0.12, 0.01],
                "led_panel_glow",
            )

    # Safety-yellow OSHA perimeter guardrails along the AGV corridor outer edge
    for ry in (-1.48, 1.48):
        for r_rail_z in (0.48, 0.92):
            _add_visual_box(
                body,
                f"guard_rail_{ry:.1f}_{r_rail_z:.2f}",
                [1.35, ry, r_rail_z],
                [1.95, 0.025, 0.025],
                "safety_yellow",
            )
        for px in (-0.50, 0.42, 1.35, 2.28, 3.22):
            _add_visual_box(
                body,
                f"guard_post_{ry:.1f}_{px:.2f}",
                [px, ry, 0.50],
                [0.035, 0.035, 0.50],
                "safety_yellow",
            )
            _add_visual_box(
                body,
                f"guard_foot_{ry:.1f}_{px:.2f}",
                [px, ry, 0.015],
                [0.075, 0.075, 0.015],
                "dark_steel",
            )

    # 3. Heavy 3-Tier Pallet Racks Flanking Left & Right Sides of the Workcell
    _add_pallet_rack(body, "rack_L", x_center=1.20, y_center=2.35)
    _add_pallet_rack(body, "rack_R", x_center=1.20, y_center=-2.35)

    # 4. Infeed Galvanized Roller Conveyor (Left of Widened Workstation)
    _add_visual_box(
        body,
        "conv_bed",
        [3.84, 1.38, WORKSTATION_TOP_Z - 0.035],
        [0.46, 0.50, 0.035],
        "rollers_mat",
    )
    _add_visual_box(
        body,
        "conv_frame_front",
        [3.38, 1.38, WORKSTATION_TOP_Z - 0.035],
        [0.02, 0.52, 0.055],
        "safety_yellow",
    )
    for sx in (3.46, 4.22):
        for sy in (0.94, 1.82):
            _add_visual_box(
                body,
                f"conv_leg_{sx:.2f}_{sy:.2f}",
                [sx, sy, (WORKSTATION_TOP_Z - 0.05) * 0.5],
                [0.04, 0.04, (WORKSTATION_TOP_Z - 0.05) * 0.5],
                "structural_steel",
            )
    # Queued downstream spare KLT tote sitting on the roller conveyor
    _add_visual_box(
        body,
        "queued_tote_1",
        [3.82, 1.48, TOTE_CENTER_Z],
        [TOTE_HALF_X, TOTE_HALF_Y, TOTE_HALF_Z],
        "klt_blue_mat",
    )

    # 5. Widened Cantilevered Stainless Inspection Workstation (y in [-0.86, +0.86], z_top = 0.83 m)
    _add_visual_box(
        body,
        "ws_tabletop",
        [WORKSTATION_CENTER_X, 0.0, WORKSTATION_TOP_Z - 0.025],
        [WORKSTATION_HALF_X, WORKSTATION_HALF_Y, 0.025],
        "brushed_steel",
    )
    _add_visual_box(
        body,
        "ws_edge_trim",
        [WORKSTATION_FRONT_X + 0.015, 0.0, WORKSTATION_TOP_Z - 0.025],
        [0.018, WORKSTATION_HALF_Y + 0.005, 0.028],
        "safety_yellow",
    )
    # Workstation tabletop is a SOLID collider flush with visual front edge so hands clear cleanly
    body.add_geom(
        name="ws_tabletop_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[WORKSTATION_CENTER_X, 0.0, WORKSTATION_TOP_Z - 0.025],
        size=[WORKSTATION_HALF_X, WORKSTATION_HALF_Y + 0.40, 0.025],
        condim=4,
        friction=[0.32, 0.008, 0.0005],
        solref=[0.025, 1.15],
        solimp=[0.90, 0.96, 0.002, 0.5, 2.0],
        contype=4,
        conaffinity=2,
        group=3,
    )
    # Low-profile (18 mm) back and side retaining lips (front edge stays flush)
    for rname, rpos, rsize in (
        (
            "ws_rim_back",
            [WORKSTATION_CENTER_X + WORKSTATION_HALF_X - 0.012, 0.0, WORKSTATION_TOP_Z + 0.009],
            [0.012, WORKSTATION_HALF_Y, 0.009],
        ),
        (
            "ws_rim_left",
            [WORKSTATION_CENTER_X, WORKSTATION_HALF_Y - 0.012, WORKSTATION_TOP_Z + 0.009],
            [WORKSTATION_HALF_X, 0.012, 0.009],
        ),
        (
            "ws_rim_right",
            [WORKSTATION_CENTER_X, -(WORKSTATION_HALF_Y - 0.012), WORKSTATION_TOP_Z + 0.009],
            [WORKSTATION_HALF_X, 0.012, 0.009],
        ),
    ):
        body.add_geom(
            name=rname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=rpos,
            size=rsize,
            condim=4,
            friction=[0.32, 0.008, 0.0005],
            solref=[0.025, 1.15],
            solimp=[0.90, 0.96, 0.002, 0.5, 2.0],
            contype=4,
            conaffinity=2,
            group=3,
        )
        _add_visual_box(body, f"{rname}_vis", rpos, rsize, "safety_yellow")
    # Recessed pedestal legs + front kickplate bumper collider
    for lx in (3.70, 4.22):
        for ly in (-0.76, 0.76):
            _add_visual_box(
                body,
                f"ws_leg_{lx:.2f}_{ly:.2f}",
                [lx, ly, (WORKSTATION_TOP_Z - 0.05) * 0.5],
                [0.045, 0.045, (WORKSTATION_TOP_Z - 0.05) * 0.5],
                "structural_steel",
            )
    _add_visual_box(body, "ws_kickplate_vis", [3.66, 0.0, 0.40], [0.07, 0.84, 0.36], "dark_steel")
    body.add_geom(
        name="ws_bumper_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[3.68, 0.0, 0.40],
        size=[0.08, 0.90, 0.38],
        contype=1,
        conaffinity=6,
        group=3,
    )
    # Overhead optical vision-inspection bar well above robot workspace (z = 1.68 m)
    for vy in (-0.78, 0.78):
        _add_visual_box(
            body, f"ws_arch_post_{vy:.2f}", [4.24, vy, 1.26], [0.03, 0.03, 0.46], "structural_steel"
        )
    _add_visual_box(body, "ws_arch_bar", [4.24, 0.0, 1.72], [0.04, 0.82, 0.04], "structural_steel")
    _add_visual_box(
        body, "ws_vision_light", [4.16, 0.0, 1.69], [0.06, 0.50, 0.015], "led_panel_glow"
    )

    # 6. Right-Side Industrial PLC Control Cabinet + Andon Stack Light
    _add_visual_box(
        body, "plc_cabinet", [3.95, -1.42, 0.72], [0.34, 0.34, 0.72], "structural_steel"
    )
    _add_visual_box(body, "plc_door_trim", [3.605, -1.42, 0.72], [0.01, 0.30, 0.64], "dark_steel")
    _add_visual_box(body, "plc_hmi", [3.595, -1.42, 1.08], [0.012, 0.16, 0.11], "plc_screen")
    _add_visual_cyl(body, "andon_pole", [3.95, -1.42, 1.62], [0.022, 0.18, 0.0], "dark_steel")
    _add_visual_cyl(
        body, "andon_amber_lens", [3.95, -1.42, 1.83], [0.042, 0.045, 0.0], "andon_amber"
    )
    _add_visual_cyl(
        body, "andon_green_lens", [3.95, -1.42, 1.92], [0.042, 0.045, 0.0], "andon_green"
    )

    # 7. Bay Spot Lights & Multi-Angle Architectural Cameras
    body.add_light(
        name="bay_workstation_spot",
        pos=[3.10, -0.35, 3.25],
        dir=[0.30, 0.12, -1.0],
        diffuse=[0.55, 0.56, 0.58],
        specular=[0.42, 0.42, 0.45],
        castshadow=False,
    )
    wide_eye = [-2.20, -1.65, 2.24]
    ws_eye = [2.62, -1.64, 1.66]
    gantry_eye = [1.45, -1.16, 1.32]
    track_eye = [-0.88, -1.30, 1.68]
    body.add_camera(
        name="wide_bay_cam",
        pos=wide_eye,
        xyaxes=_lookat_xyaxes(wide_eye, [2.15, 0.05, 0.88]),
        fovy=50.0,
    )
    body.add_camera(
        name="aisle_track_cam",
        pos=track_eye,
        xyaxes=_lookat_xyaxes(track_eye, [2.05, 0.0, 0.92]),
        fovy=48.0,
    )
    body.add_camera(
        name="workstation_cam",
        pos=ws_eye,
        xyaxes=_lookat_xyaxes(ws_eye, [3.68, 0.02, 0.92]),
        fovy=46.0,
    )
    body.add_camera(
        name="gantry_side_cam",
        pos=gantry_eye,
        xyaxes=_lookat_xyaxes(gantry_eye, [2.38, 0.0, 1.05]),
        fovy=48.0,
    )
    return spec


def get_workcell_entity_cfg() -> EntityCfg:
    """Return EntityCfg for the static/mocap-positioned industrial factory workcell."""
    return EntityCfg(
        spec_fn=get_workcell_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


def get_bollard_spec() -> mujoco.MjSpec:
    """Build a textured safety-yellow steel factory bollard with hazard chevron bands."""
    tex_paths = ensure_industrial_textures()
    spec = mujoco.MjSpec()
    _add_texture_2d(spec, "hazard_chevron_tex", str(tex_paths["hazard_chevron"]))
    _add_mat(
        spec,
        "bollard_yellow",
        rgba=[0.96, 0.74, 0.08, 1.0],
        specular=0.55,
        shininess=0.65,
        metallic=0.15,
        roughness=0.28,
    )
    _add_mat(
        spec,
        "bollard_chevron",
        rgba=[1.0, 1.0, 1.0, 1.0],
        specular=0.35,
        shininess=0.45,
        texture="hazard_chevron_tex",
        texrepeat=[3.0, 1.0],
    )
    _add_mat(
        spec,
        "bollard_base",
        rgba=[0.18, 0.20, 0.24, 1.0],
        specular=0.5,
        shininess=0.6,
        metallic=0.55,
        roughness=0.35,
    )
    body = spec.worldbody.add_body(name="bollard_body")
    body.add_geom(
        name="bollard_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        pos=[0.0, 0.0, BOLLARD_HALF_Z],
        size=[BOLLARD_RADIUS, BOLLARD_HALF_Z - BOLLARD_RADIUS, 0.0],
        contype=1,
        conaffinity=6,
        group=3,
    )
    _add_visual_box(body, "bollard_plate", [0.0, 0.0, 0.014], [0.17, 0.17, 0.014], "bollard_base")
    _add_visual_cyl(
        body,
        "bollard_post",
        [0.0, 0.0, BOLLARD_HALF_Z],
        [BOLLARD_RADIUS, BOLLARD_HALF_Z, 0.0],
        "bollard_yellow",
    )
    _add_visual_cyl(
        body,
        "bollard_ring_lo",
        [0.0, 0.0, 0.80],
        [BOLLARD_RADIUS + 0.004, 0.045, 0.0],
        "bollard_base",
    )
    _add_visual_cyl(
        body,
        "bollard_ring_hi",
        [0.0, 0.0, 0.94],
        [BOLLARD_RADIUS + 0.004, 0.045, 0.0],
        "bollard_base",
    )
    _add_visual_cyl(
        body,
        "bollard_cap",
        [0.0, 0.0, 2.0 * BOLLARD_HALF_Z + 0.012],
        [BOLLARD_RADIUS + 0.006, 0.015, 0.0],
        "bollard_base",
    )
    return spec


def get_bollard_entity_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_bollard_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(1.0, 0.0, 0.0)),
    )


def get_overhead_gantry_spec() -> mujoco.MjSpec:
    """Build an industrial overhead cable-tray & process pipe bridge with chevron beam."""
    tex_paths = ensure_industrial_textures()
    spec = mujoco.MjSpec()
    _add_texture_2d(spec, "hazard_chevron_tex", str(tex_paths["hazard_chevron"]))
    _add_mat(
        spec,
        "gantry_chevron",
        rgba=[1.0, 1.0, 1.0, 1.0],
        specular=0.35,
        shininess=0.45,
        texture="hazard_chevron_tex",
        texrepeat=[6.0, 1.0],
    )
    _add_mat(
        spec,
        "gantry_galv",
        rgba=[0.62, 0.66, 0.70, 1.0],
        specular=0.60,
        shininess=0.68,
        metallic=0.65,
        roughness=0.30,
    )
    _add_mat(
        spec,
        "pipe_air_blue",
        rgba=[0.14, 0.48, 0.84, 1.0],
        specular=0.58,
        shininess=0.68,
        metallic=0.35,
        roughness=0.28,
    )
    _add_mat(
        spec,
        "pipe_coolant_green",
        rgba=[0.12, 0.62, 0.42, 1.0],
        specular=0.58,
        shininess=0.68,
        metallic=0.35,
        roughness=0.28,
    )
    body = spec.worldbody.add_body(name="gantry_body")
    body.add_geom(
        name="gantry_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[GANTRY_HALF_X, GANTRY_HALF_Y, GANTRY_HALF_Z],
        contype=1,
        conaffinity=6,
        group=3,
    )
    _add_visual_box(
        body,
        "gantry_chevron_beam",
        [0.0, 0.0, -0.02],
        [GANTRY_HALF_X, GANTRY_HALF_Y, GANTRY_HALF_Z - 0.02],
        "gantry_chevron",
    )
    _add_visual_box(
        body, "gantry_cable_tray", [0.0, 0.0, 0.14], [0.11, GANTRY_HALF_Y, 0.05], "gantry_galv"
    )
    _add_visual_cyl(
        body,
        "gantry_pipe_air",
        [-0.07, 0.0, 0.25],
        [0.036, GANTRY_HALF_Y, 0.0],
        "pipe_air_blue",
        euler=[90.0, 0.0, 0.0],
    )
    _add_visual_cyl(
        body,
        "gantry_pipe_coolant",
        [0.07, 0.0, 0.25],
        [0.036, GANTRY_HALF_Y, 0.0],
        "pipe_coolant_green",
        euler=[90.0, 0.0, 0.0],
    )
    # Visual support stanchions extending down to the floor edge (y = ±1.24 m)
    for sy in (-1.24, 1.24):
        _add_visual_box(
            body, f"gantry_stanchion_{sy:.2f}", [0.0, sy, -0.68], [0.06, 0.06, 0.96], "gantry_galv"
        )
        _add_visual_box(
            body, f"gantry_foot_{sy:.2f}", [0.0, sy, -1.60], [0.13, 0.13, 0.025], "gantry_galv"
        )
    return spec


def get_overhead_gantry_entity_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_overhead_gantry_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(2.38, 0.0, 1.51 + GANTRY_HALF_Z)),
    )


def get_klt_tote_spec() -> mujoco.MjSpec:
    """Build a free-body 6-DoF 2-compartment open-top VDA-KLT 4115 parts carrier."""
    tex_paths = ensure_industrial_textures()
    spec = mujoco.MjSpec()
    _add_texture_2d(spec, "klt_tote_blue_tex", str(tex_paths["klt_tote_blue"]))
    _add_mat(
        spec,
        "tote_blue",
        rgba=[1.0, 1.0, 1.0, 1.0],
        specular=0.45,
        shininess=0.55,
        roughness=0.36,
        texture="klt_tote_blue_tex",
    )
    _add_mat(
        spec,
        "tote_trim_blue",
        rgba=[0.11, 0.30, 0.62, 1.0],
        specular=0.42,
        shininess=0.52,
        roughness=0.38,
    )
    _add_mat(
        spec,
        "part_machined_alu",
        rgba=[0.84, 0.87, 0.90, 1.0],
        specular=0.85,
        shininess=0.88,
        metallic=0.90,
        roughness=0.18,
    )
    _add_mat(
        spec,
        "part_anodized_copper",
        rgba=[0.82, 0.44, 0.18, 1.0],
        specular=0.78,
        shininess=0.82,
        metallic=0.85,
        roughness=0.22,
    )

    body = spec.worldbody.add_body(name="tote_body", pos=[0.0, 0.0, 0.0])
    body.add_freejoint(name=TOTE_FREEJOINT)

    # 2-compartment open-top KLT carrier walls + divider (physical gravity + Coulomb contact)
    tote_cols = (
        (
            "tote_col",
            [0.0, 0.0, -TOTE_HALF_Z + 0.009],
            [TOTE_HALF_X, TOTE_HALF_Y, 0.009],
            0.92,
            [0.32, 0.008, 0.0005],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
        (
            "tote_col_nx",
            [-0.095, 0.0, 0.004],
            [0.010, TOTE_HALF_Y, TOTE_HALF_Z - 0.004],
            0.30,
            [0.68, 0.018, 0.0008],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
        (
            "tote_col_px",
            [0.095, 0.0, 0.004],
            [0.010, TOTE_HALF_Y, TOTE_HALF_Z - 0.004],
            0.30,
            [0.68, 0.018, 0.0008],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
        (
            "tote_col_ny",
            [0.0, -0.196, 0.004],
            [TOTE_HALF_X, 0.009, TOTE_HALF_Z - 0.004],
            0.30,
            [0.68, 0.018, 0.0008],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
        (
            "tote_col_py",
            [0.0, 0.196, 0.004],
            [TOTE_HALF_X, 0.009, TOTE_HALF_Z - 0.004],
            0.30,
            [0.68, 0.018, 0.0008],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
        (
            "tote_col_mid",
            [0.0, 0.0, 0.002],
            [TOTE_HALF_X - 0.010, 0.020, TOTE_HALF_Z - 0.006],
            0.30,
            [0.68, 0.018, 0.0008],
            [0.90, 0.96, 0.002, 0.5, 2.0],
        ),
    )
    for cname, cpos, csize, cmass, cfric, csolimp in tote_cols:
        body.add_geom(
            name=cname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=cpos,
            size=csize,
            mass=cmass,
            condim=4,
            friction=cfric,
            solref=[0.025, 1.15],
            solimp=csolimp,
            contype=2,
            conaffinity=6,
            group=3,
        )

    # Matching visual outer walls, central divider rib, and low-profile machined workpieces
    _add_visual_box(
        body,
        "tote_bottom",
        [0.0, 0.0, -TOTE_HALF_Z + 0.010],
        [TOTE_HALF_X, TOTE_HALF_Y, 0.010],
        "tote_trim_blue",
    )
    _add_visual_box(
        body, "tote_wall_nx", [-0.095, 0.0, 0.0], [0.010, TOTE_HALF_Y, TOTE_HALF_Z], "tote_blue"
    )
    _add_visual_box(
        body, "tote_wall_px", [0.095, 0.0, 0.0], [0.010, TOTE_HALF_Y, TOTE_HALF_Z], "tote_blue"
    )
    _add_visual_box(
        body, "tote_wall_ny", [0.0, -0.196, 0.0], [TOTE_HALF_X, 0.009, TOTE_HALF_Z], "tote_blue"
    )
    _add_visual_box(
        body, "tote_wall_py", [0.0, 0.196, 0.0], [TOTE_HALF_X, 0.009, TOTE_HALF_Z], "tote_blue"
    )
    _add_visual_box(
        body,
        "tote_wall_mid",
        [0.0, 0.0, -0.002],
        [TOTE_HALF_X - 0.008, 0.022, TOTE_HALF_Z - 0.004],
        "tote_trim_blue",
    )
    for px, pmat in ((-0.048, "part_machined_alu"), (0.048, "part_anodized_copper")):
        _add_visual_cyl(body, f"center_pin_{px:.3f}", [px, 0.0, 0.004], [0.016, 0.036, 0.0], pmat)
    for rx in (-0.042, 0.042):
        for ry in (-TOTE_POCKET_Y, TOTE_POCKET_Y):
            _add_visual_cyl(
                body,
                f"flange_ring_{rx:.3f}_{ry:.3f}",
                [rx, ry, -TOTE_HALF_Z + 0.016],
                [0.024, 0.008, 0.0],
                "part_machined_alu",
            )
    return spec


def get_klt_tote_entity_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_klt_tote_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(3.46, 0.0, TOTE_CENTER_Z + 0.0005)),
    )


def get_goal_pad_spec() -> mujoco.MjSpec:
    """Build the glowing optical inspection docking pad reticle on the workstation."""
    spec = mujoco.MjSpec()
    _add_mat(
        spec,
        "goal_beacon_mat",
        rgba=[0.12, 0.92, 0.56, 0.95],
        specular=0.5,
        shininess=0.8,
        emission=0.95,
    )
    _add_mat(
        spec,
        "goal_pad_dark",
        rgba=[0.08, 0.14, 0.12, 0.85],
        specular=0.6,
        shininess=0.75,
        roughness=0.25,
    )
    body = spec.worldbody.add_body(name="goal_pad_body")
    _add_visual_box(
        body, "goal_center_mat", [0.0, 0.0, 0.002], [0.105, 0.205, 0.002], "goal_pad_dark"
    )
    # 4 glowing optical corner brackets tightly framing the KLT 4115 carrier
    _add_visual_box(
        body, "goal_rail_px", [0.125, 0.0, 0.004], [0.012, 0.220, 0.004], "goal_beacon_mat"
    )
    _add_visual_box(
        body, "goal_rail_nx", [-0.125, 0.0, 0.004], [0.012, 0.220, 0.004], "goal_beacon_mat"
    )
    _add_visual_box(
        body, "goal_rail_py", [0.0, 0.220, 0.004], [0.135, 0.012, 0.004], "goal_beacon_mat"
    )
    _add_visual_box(
        body, "goal_rail_ny", [0.0, -0.220, 0.004], [0.135, 0.012, 0.004], "goal_beacon_mat"
    )
    return spec


def get_goal_pad_entity_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_goal_pad_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(3.82, 0.0, WORKSTATION_TOP_Z + 0.002)),
    )
