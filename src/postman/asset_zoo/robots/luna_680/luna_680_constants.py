"""Gento Luna V3 680 asset definition and mjlab actuators."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from postman.luna.model import HOME, JOINTS, default_urdf

LUNA_BASE_JOINTS = ("luna_base_x", "luna_base_y", "luna_base_yaw")
LUNA_ALL_JOINTS = LUNA_BASE_JOINTS + JOINTS

LUNA_BASE_ANCHOR_BODY = "tracking_base_link"
LUNA_THORAX_ANCHOR_BODY = "torso_link"
LUNA_EE_ANCHOR_BODIES = ("left_tool", "right_tool")
EE_PAD_HALF_EXTENT = (0.034, 0.014, 0.024)

HEAD_COL_OFFSET = (0.0, -0.02, 0.066)
BASE_RADIUS = 0.23
HEAD_RADIUS = 0.090
HAND_RADIUS = 0.036

_STL_RECORD_DTYPE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_BASE_VIS_CACHE = _REPO_ROOT / "assets/scenes/industrial_cell/meshes/base_Link_vis.stl"

_CARBON_LINKS = frozenset(
    {
        "front_left_wheel_Link_2",
        "front_right_wheel_Link_2",
        "rear_left_wheel_Link_2",
        "rear_right_wheel_Link_2",
        "ZLD_Link",
        "YLD_Link",
        "IMU_Link",
        "XJ_Link",
        "C1_Link",
        "C2_Link",
        "C3_Link",
        "C4_Link",
        "C5_Link",
        "C6_Link",
        "C7_Link",
        "C8_Link",
        "Base_L",
        "Base_R",
        "Arm_L2_Link",
        "Arm_L4_Link",
        "Arm_L6_Link",
        "Arm_R2_Link",
        "Arm_R4_Link",
        "Arm_R6_Link",
    }
)
_GUNMETAL_LINKS = frozenset(
    {
        "base_link",
        "Leg_J1_Link",
        "Leg_J3_Link",
        "Leg_J5_Link",
        "Leg_J6_Link",
    }
)
_TEAL_LINKS = frozenset({"flange_L", "flange_R"})


def ensure_luna_base_vis_mesh(
    source_stl: Path,
    output_stl: Path | None = None,
    *,
    voxel_size: float = 0.0020,
) -> Path:
    """Cluster oversized binary STL meshes to fit MuJoCo's 200k-face STL cap."""
    target = Path(output_stl) if output_stl is not None else _BASE_VIS_CACHE
    if target.is_file() and target.stat().st_size > 1024:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with source_stl.open("rb") as stream:
        stream.seek(80)
        tri_count = int.from_bytes(stream.read(4), "little")
        verts = np.fromfile(stream, dtype=_STL_RECORD_DTYPE, count=tri_count)["vertices"]

    flat = verts.reshape(-1, 3).astype(np.float64)
    origin = flat.min(axis=0)
    voxel = np.floor((flat - origin) / voxel_size).astype(np.int32)
    _, unique_inv = np.unique(voxel, axis=0, return_inverse=True)
    num_clusters = int(unique_inv.max()) + 1
    sums = np.zeros((num_clusters, 3), dtype=np.float64)
    counts = np.bincount(unique_inv, minlength=num_clusters).astype(np.float64)
    np.add.at(sums, unique_inv, flat)
    centroids = (sums / counts[:, None]).astype(np.float32)

    tri_idx = unique_inv.reshape(-1, 3)
    valid = (
        (tri_idx[:, 0] != tri_idx[:, 1])
        & (tri_idx[:, 1] != tri_idx[:, 2])
        & (tri_idx[:, 0] != tri_idx[:, 2])
    )
    tri_idx = tri_idx[valid]
    _, unique_tri = np.unique(np.sort(tri_idx, axis=1), axis=0, return_index=True)
    tri_idx = tri_idx[unique_tri]

    out_verts = centroids[tri_idx]
    normals = np.cross(out_verts[:, 1] - out_verts[:, 0], out_verts[:, 2] - out_verts[:, 0])
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    keep = norms[:, 0] > 1e-10
    out_verts = out_verts[keep]
    normals = (normals[keep] / norms[keep]).astype(np.float32)

    records = np.zeros(len(out_verts), dtype=_STL_RECORD_DTYPE)
    records["normal"] = normals
    records["vertices"] = out_verts
    with target.open("wb") as stream:
        stream.write(b"Luna680 voxel-clustered base visual mesh".ljust(80, b"\x00")[:80])
        stream.write(len(records).to_bytes(4, "little"))
        records.tofile(stream)
    return target


def _resolve_package_mesh(urdf_path: Path, filename: str) -> Path:
    if filename.startswith("package://"):
        rel = Path(filename.removeprefix("package://"))
        resolved = next((p / rel for p in urdf_path.parents if (p / rel).is_file()), None)
        if resolved is None:
            raise FileNotFoundError(f"missing Luna mesh {filename}")
        return resolved
    return urdf_path.parent / filename


def _add_robot_materials(spec: mujoco.MjSpec) -> None:
    mats = (
        ("luna_silver", [0.68, 0.72, 0.78, 1.0], 0.62, 0.75, 0.42, 0.28),
        ("luna_gunmetal", [0.24, 0.27, 0.33, 1.0], 0.68, 0.70, 0.58, 0.32),
        ("luna_carbon", [0.13, 0.14, 0.17, 1.0], 0.40, 0.48, 0.18, 0.48),
        ("luna_teal", [0.06, 0.72, 0.82, 1.0], 0.65, 0.78, 0.40, 0.25),
        ("luna_visor", [0.04, 0.08, 0.13, 1.0], 0.85, 0.90, 0.20, 0.12),
        ("luna_pad_rubber", [0.14, 0.16, 0.19, 1.0], 0.20, 0.25, 0.0, 0.78),
    )
    for name, rgba, spec_val, shiny, metal, rough in mats:
        mat = spec.add_material(name=name, rgba=rgba, specular=spec_val, shininess=shiny)
        mat.metallic = metal
        mat.roughness = rough


def _material_for_link(link_name: str) -> str:
    if link_name in _CARBON_LINKS:
        return "luna_carbon"
    if link_name in _GUNMETAL_LINKS:
        return "luna_gunmetal"
    if link_name in _TEAL_LINKS:
        return "luna_teal"
    return "luna_silver"


def get_luna_680_spec(
    *, visual_meshes: bool = True, urdf_path: Path | None = None
) -> mujoco.MjSpec:
    """Build an mjlab-ready MjSpec for Luna 680 with planar base and metallic visuals."""
    source_urdf = Path(urdf_path) if urdf_path is not None else default_urdf()
    root = ET.parse(source_urdf).getroot()
    ext = root.find("mujoco")
    if ext is None:
        ext = ET.SubElement(root, "mujoco")
    compiler = ext.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(ext, "compiler")
    compiler.attrib.update(
        fusestatic="false",
        strippath="false",
        discardvisual="false" if visual_meshes else "true",
    )
    for link in root.findall("link"):
        for col in link.findall("collision"):
            link.remove(col)
        if not visual_meshes:
            for vis in link.findall("visual"):
                link.remove(vis)
            continue
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            mesh_path = _resolve_package_mesh(source_urdf, mesh.attrib["filename"])
            if mesh_path.stat().st_size > 10_000_084:
                mesh_path = ensure_luna_base_vis_mesh(mesh_path)
            mesh.set("filename", str(mesh_path))

    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    _add_robot_materials(spec)
    for mesh in spec.meshes:
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

    for body in spec.bodies:
        body.gravcomp = 1.0
        if body.name == "world":
            continue
        mat_name = _material_for_link(body.name)
        for geom in body.geoms:
            geom.contype = 0
            geom.conaffinity = 0
            geom.group = 1
            geom.rgba = [1.0, 1.0, 1.0, 1.0]
            geom.material = mat_name

    chassis = spec.body("base_link")
    for idx, name in enumerate(LUNA_BASE_JOINTS):
        axis = [0.0, 0.0, 0.0]
        axis[idx] = 1.0
        jtype = mujoco.mjtJoint.mjJNT_SLIDE if idx < 2 else mujoco.mjtJoint.mjJNT_HINGE
        chassis.add_joint(name=name, type=jtype, axis=axis, armature=0.1)

    chassis.add_geom(
        name="base_col_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.20, 0.20, 0.16],
        pos=[0.0, 0.0, 0.22],
        mass=1e-6,
        contype=4,
        conaffinity=1,
        group=3,
    )
    chassis.add_geom(
        name="base_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[BASE_RADIUS, 0.0, 0.0],
        pos=[0.0, 0.0, 0.26],
        mass=1e-6,
        contype=4,
        conaffinity=1,
        group=3,
    )
    head_body = spec.body("Head_J2_Link")
    head_body.add_geom(
        name="head_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[HEAD_RADIUS, 0.0, 0.0],
        pos=list(HEAD_COL_OFFSET),
        mass=1e-6,
        contype=4,
        conaffinity=1,
        group=3,
    )
    # Decorative translucent visor bar + camera lens housing ahead of Head_J2_Link.
    head_body.add_geom(
        name="head_visor_bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.048, 0.012, 0.014],
        pos=[0.0, -0.078, 0.068],
        mass=1e-6,
        contype=0,
        conaffinity=0,
        material="luna_visor",
        group=1,
    )
    head_body.add_camera(
        name="head_cam",
        pos=[0.0, -0.105, 0.068],
        xyaxes=[-1.0, 0.0, 0.0, 0.0, -0.18, 0.9837],
        fovy=62.0,
    )
    for side in ("L", "R"):
        spec.body(f"Arm_{side}1_Link").add_geom(
            name=f"shoulder_{side}_col",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.072, 0.0, 0.0],
            pos=[0.0, 0.0, -0.02],
            mass=1e-6,
            contype=4,
            conaffinity=1,
            group=3,
        )
    for hand, tool_name in zip(("flange_L", "flange_R"), LUNA_EE_ANCHOR_BODIES, strict=True):
        hand_body = spec.body(hand)
        hand_body.add_geom(
            name=f"{hand}_ft_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.032, 0.009, 0.0],
            pos=[0.0, 0.0, 0.010],
            mass=1e-6,
            contype=0,
            conaffinity=0,
            material="luna_teal",
            group=1,
        )
        hand_body.add_geom(
            name=f"{hand}_stem",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.017, 0.013, 0.016],
            pos=[0.0, 0.0, 0.028],
            mass=1e-6,
            contype=0,
            conaffinity=0,
            material="luna_carbon",
            group=1,
        )
        tool_body = spec.body(tool_name)
        for prim_name, gtype, gpos, gsize, gmass in (
            (
                f"{tool_name}_pad_core",
                mujoco.mjtGeom.mjGEOM_BOX,
                [0.0, 0.0, -0.004],
                [0.022, 0.014, 0.022],
                0.04,
            ),
            (
                f"{tool_name}_tip_front",
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                [0.020, 0.0, -0.004],
                [0.014, 0.010, 0.0],
                0.02,
            ),
            (
                f"{tool_name}_tip_rear",
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                [-0.020, 0.0, -0.004],
                [0.014, 0.010, 0.0],
                0.02,
            ),
        ):
            tool_body.add_geom(
                name=prim_name,
                type=gtype,
                pos=gpos,
                size=gsize,
                mass=gmass,
                condim=4,
                friction=[0.85, 0.022, 0.001],
                solref=[0.025, 1.15],
                solimp=[0.90, 0.96, 0.002, 0.5, 2.0],
                contype=2,
                conaffinity=7,
                material="luna_pad_rubber",
                group=1,
            )
        tool_body.add_geom(
            name=f"{tool_name}_cap",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.020],
            size=[0.024, 0.011, 0.003],
            mass=1e-6,
            contype=0,
            conaffinity=0,
            material="luna_teal",
            group=1,
        )
    return spec


def build_luna_680_articulation(
    urdf_path: Path | None = None,
) -> EntityArticulationInfoCfg:
    """Build matched critically-damped actuators for base + 22 rotary Luna joints."""
    source_urdf = Path(urdf_path) if urdf_path is not None else default_urdf()
    root = ET.parse(source_urdf).getroot()
    effort_by_joint: dict[str, float] = {}
    for joint in root.findall("joint"):
        lim = joint.find("limit")
        if lim is not None:
            effort_by_joint[joint.attrib["name"]] = float(lim.attrib["effort"])

    actuators: list[BuiltinPositionActuatorCfg | BuiltinVelocityActuatorCfg] = [
        BuiltinVelocityActuatorCfg(
            target_names_expr=("luna_base_x", "luna_base_y"),
            damping=450.0,
            effort_limit=600.0,
            armature=0.1,
        ),
        BuiltinVelocityActuatorCfg(
            target_names_expr=("luna_base_yaw",),
            damping=140.0,
            effort_limit=220.0,
            armature=0.1,
        ),
    ]
    for idx, name in enumerate(JOINTS):
        if idx < 3:
            kp, kv, arm = 1100.0, 110.0, 0.12
        elif idx < 6:
            kp, kv, arm = 800.0, 80.0, 0.12
        else:
            kp, kv, arm = 160.0, 16.0, 0.05
        actuators.append(
            BuiltinPositionActuatorCfg(
                target_names_expr=(name,),
                stiffness=kp,
                damping=kv,
                effort_limit=effort_by_joint[name],
                armature=arm,
            )
        )
    return EntityArticulationInfoCfg(actuators=tuple(actuators))


LUNA_680_ARTICULATION = build_luna_680_articulation()


def get_luna_680_robot_cfg(*, visual_meshes: bool | None = None) -> EntityCfg:
    """Return an EntityCfg for Gento Luna V3 680 in mjlab environments."""
    if visual_meshes is None:
        visual_meshes = os.environ.get("POSTMAN_LUNA_NO_VISUAL_MESHES", "0") != "1"
    init_q = {name: float(HOME[i]) for i, name in enumerate(JOINTS)}
    for name in LUNA_BASE_JOINTS:
        init_q[name] = 0.0
    return EntityCfg(
        spec_fn=lambda: get_luna_680_spec(visual_meshes=visual_meshes),
        articulation=LUNA_680_ARTICULATION,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos=init_q,
            joint_vel={".*": 0.0},
        ),
    )
