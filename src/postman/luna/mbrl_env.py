"""Whole-body navigation and box-pushing environments for Luna 680 MBRL."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
import torch

from .control import PRECISION_WBC, WbcProfile
from .model import BASE_RATE, DT, HOME, JOINTS, LunaModel
from .precision_env import anisotropic_angle_error

OBS_DIM = 77
ACTION_DIM = 10
EPISODE = 280
SUBSTEPS = 5
JOINT_SCALE = 0.5
LEAD_TIME = 0.10

BASE_JOINTS = ("mbrl_base_x", "mbrl_base_y", "mbrl_base_yaw")
BOX_JOINTS = ("box_x", "box_y", "box_yaw")

HAND_OFFSET = np.array([0.22, 0.20, 0.18], dtype=np.float32)
BASE_ACCEL = np.array([0.42, 0.38, 0.65], dtype=np.float32)
BASE_JERK = np.array([2.20, 2.00, 3.20], dtype=np.float32)
MBRL_JOINT_RATE = np.array(
    [0.24, 0.80, 1.60, 0.80, 0.24, 0.30] + [0.50] * 14 + [0.50, 0.50],
    dtype=np.float32,
)
OMEGA_BASE = 6.5
OMEGA_CROUCH = 6.5
MAX_CROUCH = 0.68
MAX_CROUCH_VEL = 1.10
MAX_CROUCH_ACC = 3.50
STANDING_TOP_Z = 1.6891
HEAD_COL_OFFSET = (0.0, -0.02, 0.066)

BASE_RADIUS = 0.23
HAND_RADIUS = 0.055
HEAD_RADIUS = 0.090
OBS_RADIUS = 0.12
OVERHEAD_HALF_X = 0.13
OVERHEAD_HALF_Y = 0.95
OVERHEAD_HALF_Z = 0.12
BOX_HALF = np.array([0.14, 0.22, 0.22], dtype=np.float32)
BOX_Z = 0.90
COM_HEIGHT = 0.4288
GRAVITY = 9.81

WBC_PROFILE = WbcProfile(
    name="mbrl_wbc",
    xyz_gain=PRECISION_WBC.xyz_gain,
    rotation_gain=PRECISION_WBC.rotation_gain,
    rotation_weight=0.16,
    damping=PRECISION_WBC.damping,
    residual_gain=0.0,
    residual_width=1.0,
    residual_rotation_weight=0.0,
    position_margin=PRECISION_WBC.position_margin,
)
WAIST_FREEDOM = 0.0
WAIST_FREEDOM_VEC = (0.0, 0.0, 0.0, 0.0, 0.0, 0.02)
BASE_ASSIST_FREEDOM = (0.24, 0.24, 0.16)
COM_WBC_WEIGHT = 2.4
COM_WBC_GAIN = 2.8
BASE_SMOOTH_ALPHA = 0.48
JOINT_SMOOTH_ALPHA = 0.72


def wrap_angle_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def wrap_angle_np(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rotate_xy_torch(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    x, y = xy.unbind(-1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def _compute_home_geometry(robot: LunaModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hands, rots, _ = robot.kinematics(HOME[None])
    com, _ = robot.center_of_mass(HOME)
    return (
        hands[0].astype(np.float32),
        rots[0].astype(np.float32),
        com[:2].astype(np.float32),
    )


def mbrl_model(robot: LunaModel) -> mujoco.MjModel:
    """Build a MuJoCo model with planar base, critically-damped servos, 3D obstacles, and box."""
    spec = robot.spec.copy()
    spec.option.timestep = DT / SUBSTEPS
    for idx, name in enumerate(JOINTS):
        act = spec.actuator(name)
        if idx < 3:
            kp, kv = 1100.0, 110.0
        elif idx < 6:
            kp, kv = 800.0, 80.0
        else:
            kp, kv = 160.0, 16.0
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv

    chassis = spec.body("base_link")
    for index, name in enumerate(BASE_JOINTS):
        axis = [0.0, 0.0, 0.0]
        axis[index] = 1.0
        joint_type = mujoco.mjtJoint.mjJNT_SLIDE if index < 2 else mujoco.mjtJoint.mjJNT_HINGE
        chassis.add_joint(name=name, type=joint_type, axis=axis)
        gain = 450.0 if index < 2 else 140.0
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_velocity(gain)

    chassis.add_geom(
        name="base_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[BASE_RADIUS, 0.25, 0.0],
        pos=[0.0, 0.0, 0.28],
        mass=1e-6,
        contype=4,
        conaffinity=1,
    )
    spec.body("Head_J2_Link").add_geom(
        name="head_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[HEAD_RADIUS, 0.0, 0.0],
        pos=list(HEAD_COL_OFFSET),
        mass=1e-6,
        contype=4,
        conaffinity=1,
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
        )
    for hand in ("flange_L", "flange_R"):
        spec.body(hand).add_geom(
            name=f"{hand}_pad",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[HAND_RADIUS, 0.0, 0.0],
            pos=[0.0, 0.0, 0.0],
            mass=1e-6,
            contype=2,
            conaffinity=3,
        )

    obstacle = spec.worldbody.add_body(name="obstacle", mocap=True, pos=[1.2, 0.0, 0.60])
    obstacle.add_geom(
        name="obs_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[OBS_RADIUS, 0.60, 0.0],
        contype=1,
        conaffinity=7,
    )
    obstacle2 = spec.worldbody.add_body(name="obstacle2", mocap=True, pos=[-10.0, 0.0, 0.60])
    obstacle2.add_geom(
        name="obs2_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[OBS_RADIUS, 0.60, 0.0],
        contype=1,
        conaffinity=7,
    )
    overhead = spec.worldbody.add_body(name="overhead", mocap=True, pos=[-10.0, 0.0, 3.20])
    overhead.add_geom(
        name="oh_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[OVERHEAD_HALF_X, OVERHEAD_HALF_Y, OVERHEAD_HALF_Z],
        contype=1,
        conaffinity=7,
    )

    box = spec.worldbody.add_body(name="box", pos=[0.0, 0.0, float(BOX_Z)])
    box.add_joint(name="box_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1.0, 0.0, 0.0],
                  damping=20.0)
    box.add_joint(name="box_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 1.0, 0.0],
                  damping=20.0)
    box.add_joint(name="box_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0],
                  damping=3.0)
    box.add_geom(
        name="box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=BOX_HALF.tolist(),
        mass=3.0,
        contype=2,
        conaffinity=2,
    )
    return spec.compile()


def _hand_clearance(base_pose: np.ndarray, obs_xy: np.ndarray) -> np.ndarray:
    """Minimum horizontal clearance between HOME hands at base_pose and obstacle."""
    yaw = base_pose[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    hx, hy = 0.4082, 0.1862
    left = np.stack((base_pose[:, 0] + hx * c - hy * s, base_pose[:, 1] + hx * s + hy * c), -1)
    right = np.stack((base_pose[:, 0] + hx * c + hy * s, base_pose[:, 1] + hx * s - hy * c), -1)
    dist = np.minimum(np.linalg.norm(left - obs_xy, axis=-1),
                      np.linalg.norm(right - obs_xy, axis=-1))
    return dist - (HAND_RADIUS + OBS_RADIUS)


def _sample_nav_scenarios(rng: np.random.Generator, count: int):
    init_list, goal_list, obs_list = [], [], []
    collected = 0
    while collected < count:
        batch = max(256, (count - collected) * 2)
        init_base = np.zeros((batch, 3), dtype=np.float32)
        init_base[:, 2] = rng.uniform(-0.10, 0.10, batch)
        gx = rng.uniform(1.14, 1.32, batch)
        gy = rng.uniform(-0.30, 0.30, batch)
        gyaw = rng.uniform(-0.30, 0.30, batch)
        goal = np.stack((gx, gy, gyaw), axis=-1).astype(np.float32)
        alpha = rng.uniform(0.53, 0.59, batch)
        norm = np.maximum(np.hypot(gx, gy), 1e-6)
        perp_x, perp_y = -gy / norm, gx / norm
        lat = rng.uniform(-0.09, 0.09, batch)
        obs = np.stack((alpha * gx + lat * perp_x, alpha * gy + lat * perp_y), axis=-1).astype(
            np.float32
        )

        c_base0 = np.linalg.norm(obs, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand0 = _hand_clearance(init_base, obs)
        c_base_g = np.linalg.norm(obs - goal[:, :2], axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand_g = _hand_clearance(goal, obs)
        g_xy = goal[:, :2]
        t = np.clip(np.sum(obs * g_xy, axis=-1) / np.maximum(np.sum(g_xy * g_xy, axis=-1), 1e-6),
                    0.0, 1.0)
        seg_dist = np.linalg.norm(obs - t[:, None] * g_xy, axis=-1)
        valid = (
            (c_base0 >= 0.22)
            & (c_hand0 >= 0.10)
            & (c_base_g >= 0.12)
            & (c_hand_g >= 0.10)
            & (seg_dist <= 0.16)
        )
        take = min(int(valid.sum()), count - collected)
        if take > 0:
            sel = np.flatnonzero(valid)[:take]
            init_list.append(init_base[sel])
            goal_list.append(goal[sel])
            obs_list.append(obs[sel])
            collected += take
    return np.concatenate(init_list), np.concatenate(goal_list), np.concatenate(obs_list)


def _sample_push_scenarios(rng: np.random.Generator, count: int):
    init_list, box_list, goal_list, obs_list = [], [], [], []
    collected = 0
    while collected < count:
        batch = max(256, (count - collected) * 2)
        init_base = np.zeros((batch, 3), dtype=np.float32)
        init_base[:, 2] = rng.uniform(-0.08, 0.08, batch)
        bx = rng.uniform(0.60, 0.67, batch)
        by = rng.uniform(-0.12, 0.12, batch)
        byaw = rng.uniform(-0.15, 0.15, batch)
        box = np.stack((bx, by, byaw), axis=-1).astype(np.float32)
        pgx = bx + rng.uniform(0.36, 0.48, batch)
        pgy = np.clip(by + rng.uniform(-0.20, 0.20, batch), -0.28, 0.28)
        pgyaw = np.arctan2(pgy - by, pgx - bx)
        goal = np.stack((pgx, pgy, pgyaw), axis=-1).astype(np.float32)
        side = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), batch)
        ox = 0.5 * (bx + pgx) + rng.uniform(-0.06, 0.06, batch)
        oy = 0.5 * (by + pgy) + side * rng.uniform(0.42, 0.52, batch)
        obs = np.stack((ox, oy), axis=-1).astype(np.float32)

        c_base0 = np.linalg.norm(obs, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand0 = _hand_clearance(init_base, obs)
        d_obs_g = np.linalg.norm(obs - goal[:, :2], axis=-1)
        valid = (c_base0 >= 0.15) & (c_hand0 >= 0.15) & (d_obs_g >= 0.38)
        take = min(int(valid.sum()), count - collected)
        if take > 0:
            sel = np.flatnonzero(valid)[:take]
            init_list.append(init_base[sel])
            box_list.append(box[sel])
            goal_list.append(goal[sel])
            obs_list.append(obs[sel])
            collected += take
    return (
        np.concatenate(init_list),
        np.concatenate(box_list),
        np.concatenate(goal_list),
        np.concatenate(obs_list),
    )


def _sample_gauntlet_scenarios(rng: np.random.Generator, count: int):
    init_list, goal_list, obs1_list, obs2_list, oh_list = [], [], [], [], []
    collected = 0
    while collected < count:
        batch = max(256, (count - collected) * 2)
        init_base = np.zeros((batch, 3), dtype=np.float32)
        init_base[:, 2] = rng.uniform(-0.08, 0.08, batch)
        gx = rng.uniform(1.98, 2.08, batch)
        gy = rng.uniform(-0.14, 0.14, batch)
        gyaw = rng.uniform(-0.20, 0.20, batch)
        goal = np.stack((gx, gy, gyaw), axis=-1).astype(np.float32)

        side = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), batch)
        ox1 = rng.uniform(0.71, 0.76, batch)
        oy1 = 0.28 * gy + side * rng.uniform(0.20, 0.24, batch)
        ox2 = rng.uniform(1.52, 1.58, batch)
        oy2 = 0.72 * gy - side * rng.uniform(0.20, 0.24, batch)
        obs1 = np.stack((ox1, oy1), axis=-1).astype(np.float32)
        obs2 = np.stack((ox2, oy2), axis=-1).astype(np.float32)

        oh_x = 0.5 * (ox1 + ox2) + rng.uniform(-0.03, 0.03, batch)
        oh_y = 0.5 * gy
        oh_yaw = rng.uniform(-0.10, 0.10, batch)
        oh_z_bottom = rng.uniform(1.50, 1.55, batch)
        oh = np.stack((oh_x, oh_y, oh_yaw, oh_z_bottom), axis=-1).astype(np.float32)

        c_base0 = np.linalg.norm(obs1, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand0 = _hand_clearance(init_base, obs1)
        c_base_g = np.linalg.norm(obs2 - goal[:, :2], axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand_g = _hand_clearance(goal, obs2)
        c_12 = np.linalg.norm(obs2 - obs1, axis=-1) - 2.0 * OBS_RADIUS
        d1_line = np.abs(oy1 - (ox1 / gx) * gy) - (BASE_RADIUS + OBS_RADIUS)
        d2_line = np.abs(oy2 - (ox2 / gx) * gy) - (BASE_RADIUS + OBS_RADIUS)
        valid = (
            (c_base0 >= 0.22)
            & (c_hand0 >= 0.12)
            & (c_base_g >= 0.14)
            & (c_hand_g >= 0.10)
            & (c_12 >= 0.62)
            & (d1_line <= -0.06)
            & (d2_line <= -0.06)
        )
        take = min(int(valid.sum()), count - collected)
        if take > 0:
            sel = np.flatnonzero(valid)[:take]
            init_list.append(init_base[sel])
            goal_list.append(goal[sel])
            obs1_list.append(obs1[sel])
            obs2_list.append(obs2[sel])
            oh_list.append(oh[sel])
            collected += take
    return (
        np.concatenate(init_list),
        np.concatenate(goal_list),
        np.concatenate(obs1_list),
        np.concatenate(obs2_list),
        np.concatenate(oh_list),
    )


def make_scenarios(
    seed: int = 680,
    train_count: int = 2048,
    val_count: int = 256,
    test_count: int = 256,
) -> dict[str, np.ndarray]:
    """Generate disjoint train/val/test navigation, gauntlet, and box-pushing scenario splits."""
    rng = np.random.default_rng(seed)
    counts = ((0, train_count), (1, val_count), (2, test_count))
    total = sum(c for _, c in counts)
    split = np.empty(total, dtype=np.int64)
    is_push = np.empty(total, dtype=np.float32)
    is_gauntlet = np.empty(total, dtype=np.float32)
    init_base = np.empty((total, 3), dtype=np.float32)
    goal_pose = np.empty((total, 3), dtype=np.float32)
    obs_xy = np.empty((total, 2), dtype=np.float32)
    obs2_xy = np.full((total, 2), np.array([-10.0, 0.0], dtype=np.float32), dtype=np.float32)
    overhead_pose = np.full(
        (total, 4), np.array([-10.0, 0.0, 0.0, 3.0], dtype=np.float32), dtype=np.float32
    )
    init_box = np.full((total, 3), np.array([-3.0, 0.0, 0.0], dtype=np.float32), dtype=np.float32)

    cursor = 0
    for split_id, count in counts:
        if count <= 0:
            continue
        nav_n = count // 4
        push_n = count // 4
        gaunt_n = count - nav_n - push_n
        split[cursor : cursor + count] = split_id

        if nav_n > 0:
            n_slice = slice(cursor, cursor + nav_n)
            is_push[n_slice] = 0.0
            is_gauntlet[n_slice] = 0.0
            init_base[n_slice], goal_pose[n_slice], obs_xy[n_slice] = _sample_nav_scenarios(
                rng, nav_n
            )

        if gaunt_n > 0:
            g_slice = slice(cursor + nav_n, cursor + nav_n + gaunt_n)
            is_push[g_slice] = 0.0
            is_gauntlet[g_slice] = 1.0
            (
                init_base[g_slice],
                goal_pose[g_slice],
                obs_xy[g_slice],
                obs2_xy[g_slice],
                overhead_pose[g_slice],
            ) = _sample_gauntlet_scenarios(rng, gaunt_n)

        if push_n > 0:
            p_slice = slice(cursor + nav_n + gaunt_n, cursor + count)
            is_push[p_slice] = 1.0
            is_gauntlet[p_slice] = 0.0
            (
                init_base[p_slice],
                init_box[p_slice],
                goal_pose[p_slice],
                obs_xy[p_slice],
            ) = _sample_push_scenarios(rng, push_n)
        cursor += count

    return {
        "split": split,
        "is_push": is_push,
        "is_gauntlet": is_gauntlet,
        "init_base": init_base,
        "goal_pose": goal_pose,
        "obs_xy": obs_xy,
        "obs2_xy": obs2_xy,
        "overhead_pose": overhead_pose,
        "init_box": init_box,
    }


def wbc_decode(
    q: torch.Tensor,
    prev_q_cmd: torch.Tensor,
    prev_base_cmd: torch.Tensor,
    action: torch.Tensor,
    hands_body: torch.Tensor,
    rots_body: torch.Tensor,
    axes_body: torch.Tensor,
    anchors_body: torch.Tensor,
    com_body_xy: torch.Tensor,
    sub_com_body: torch.Tensor,
    home_hands: torch.Tensor,
    home_rots: torch.Tensor,
    home_com_xy: torch.Tensor,
    chain: torch.Tensor,
    bounds: torch.Tensor,
    joint_rate: torch.Tensor,
    base_rate: torch.Tensor,
    base_accel: torch.Tensor,
    hand_offset: torch.Tensor,
    sub_mass_ratio: torch.Tensor,
    weights_ext: torch.Tensor,
    freedom_ext: torch.Tensor,
    reg_ext: torch.Tensor,
    home_q: torch.Tensor | None = None,
    dt: float = DT,
    prev_base_acc: torch.Tensor | None = None,
    prev_crouch: torch.Tensor | None = None,
    prev_crouch_vel: torch.Tensor | None = None,
    base_jerk: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode 10-D action via coupled 25-DoF WBC, pantograph crouch, and 2nd-order filter."""
    action = action.clamp(-1.0, 1.0)
    bsz = len(q)
    if prev_base_acc is None:
        prev_base_acc = torch.zeros_like(prev_base_cmd)
    if prev_crouch is None:
        prev_crouch = torch.zeros(bsz, dtype=q.dtype, device=q.device)
    if prev_crouch_vel is None:
        prev_crouch_vel = torch.zeros(bsz, dtype=q.dtype, device=q.device)
    if base_jerk is None:
        base_jerk = torch.as_tensor(BASE_JERK, dtype=q.dtype, device=q.device)

    # 2nd-order critically-damped crouch filter driving sagittal leg/torso pantograph
    u_crouch = action[:, 9].clamp(0.0, 1.0)
    acc_c = (
        (OMEGA_CROUCH**2) * (u_crouch - prev_crouch) - 2.0 * OMEGA_CROUCH * prev_crouch_vel
    ).clamp(-MAX_CROUCH_ACC, MAX_CROUCH_ACC)
    crouch_vel = (prev_crouch_vel + dt * acc_c).clamp(-MAX_CROUCH_VEL, MAX_CROUCH_VEL)
    crouch_raw = prev_crouch + dt * crouch_vel
    hit_c_lo = (crouch_raw <= 0.0) & (crouch_vel < 0.0)
    hit_c_hi = (crouch_raw >= 1.0) & (crouch_vel > 0.0)
    crouch = crouch_raw.clamp(0.0, 1.0)
    crouch_vel = torch.where(hit_c_lo | hit_c_hi, 0.0, crouch_vel)

    alpha = MAX_CROUCH * crouch
    torso_drop = 0.215 * alpha + 0.198 * alpha.square()

    goal_offset = action[:, 3:9].reshape(-1, 2, 3) * hand_offset[None, None]
    goal_hands = home_hands[None] + goal_offset
    sep_y = goal_hands[:, 0, 1] - goal_hands[:, 1, 1]
    def_y = torch.relu(0.16 - sep_y)
    gx_c = goal_hands[:, :, 0].clamp(min=0.22)
    gy_c = torch.stack(
        (goal_hands[:, 0, 1] + 0.5 * def_y, goal_hands[:, 1, 1] - 0.5 * def_y), dim=-1
    )
    goal_hands = torch.stack(
        (
            gx_c,
            gy_c,
            goal_hands[:, :, 2] - torso_drop[:, None],
        ),
        dim=-1,
    )
    mean_off_x = 0.5 * (goal_offset[:, 0, 0] + goal_offset[:, 1, 0])
    mean_off_y = 0.5 * (goal_offset[:, 0, 1] + goal_offset[:, 1, 1])
    reach_mag = torch.hypot(
        torch.relu(mean_off_x - 0.04),
        torch.relu(mean_off_y.abs() - 0.04) * (mean_off_x > -0.02).float(),
    )
    assist_gate = (reach_mag / 0.08).clamp(0.0, 1.0)
    xyz_err = goal_hands - hands_body
    rpy_err = anisotropic_angle_error(home_rots[None], rots_body)
    hand_vel = torch.cat(
        (WBC_PROFILE.xyz_gain * xyz_err, WBC_PROFILE.rotation_gain * rpy_err), dim=-1
    ).reshape(bsz, 12)
    com_vel = -COM_WBC_GAIN * (com_body_xy - home_com_xy[None])
    task_vel = torch.cat((hand_vel, com_vel), dim=-1) * weights_ext

    # 22-DoF arm/waist hand Jacobian [B, 12, 22]
    direction = hands_body[:, :, None] - anchors_body[:, None]
    jac_pos = torch.linalg.cross(axes_body[:, None].expand_as(direction), direction)
    jac_rot = axes_body[:, None].expand_as(jac_pos)
    jac_joints = (torch.cat((jac_pos, jac_rot), dim=-1) * chain).transpose(-1, -2).reshape(
        bsz, 12, 22
    )

    # 3-DoF planar mobile-base Jacobian for world-aligned dual-arm synergy [B, 12, 3]
    px = hands_body[:, :, 0]
    py = hands_body[:, :, 1]
    zeros = torch.zeros_like(px)
    ones = torch.ones_like(px)
    jac_base_l = torch.stack(
        (
            torch.stack((ones[:, 0], zeros[:, 0], -py[:, 0]), dim=-1),
            torch.stack((zeros[:, 0], ones[:, 0], px[:, 0]), dim=-1),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.stack((zeros[:, 0], zeros[:, 0], ones[:, 0]), dim=-1),
        ),
        dim=1,
    )
    jac_base_r = torch.stack(
        (
            torch.stack((ones[:, 1], zeros[:, 1], -py[:, 1]), dim=-1),
            torch.stack((zeros[:, 1], ones[:, 1], px[:, 1]), dim=-1),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.zeros((bsz, 3), dtype=q.dtype, device=q.device),
            torch.stack((zeros[:, 1], zeros[:, 1], ones[:, 1]), dim=-1),
        ),
        dim=1,
    )
    jac_base = torch.cat((jac_base_l, jac_base_r), dim=1) * assist_gate[:, None, None]
    jac_hands_wb = torch.cat((jac_base, jac_joints), dim=-1)

    # Exact subtree horizontal CoM Jacobian [B, 2, 25]
    jac_com_full = sub_mass_ratio[None, :, None] * torch.linalg.cross(
        axes_body, sub_com_body - anchors_body
    )
    jac_com_xy = jac_com_full[:, :, :2].transpose(1, 2)
    jac_com_wb = torch.cat(
        (torch.zeros((bsz, 2, 3), dtype=q.dtype, device=q.device), jac_com_xy), dim=-1
    )

    jac_wb = torch.cat((jac_hands_wb, jac_com_wb), dim=1)
    weighted = jac_wb * weights_ext[None, :, None]
    transpose = weighted.transpose(1, 2) * freedom_ext

    low, high = bounds[:, 0], bounds[:, 1]
    pull_all = (transpose @ task_vel[..., None]).squeeze(-1)
    pull_j = pull_all[:, 3:]
    room = torch.where(pull_j >= 0.0, high - q, q - low)
    limit_weight = ((room - WBC_PROFILE.position_margin) / 0.055).clamp(0.08, 1.0)
    base_ones = torch.ones((bsz, 3), dtype=q.dtype, device=q.device)
    transpose = transpose * torch.cat((base_ones, limit_weight), dim=-1)[..., None]

    normal = weighted @ transpose + reg_ext
    sol = torch.linalg.solve_ex(normal, task_vel[..., None], check_errors=False).result
    wb_rates = (transpose @ sol).squeeze(-1)
    if home_q is not None:
        v_null = torch.zeros_like(wb_rates)
        v_null[:, 8] = 2.4 * (home_q[5] - q[:, 5])
        v_null[:, 9:23] = 0.25 * (home_q[6:20] - q[:, 6:20])
        null_task = (weighted @ v_null[..., None]).squeeze(-1)
        null_sol = torch.linalg.solve_ex(normal, null_task[..., None], check_errors=False).result
        wb_rates = wb_rates + v_null - (transpose @ null_sol).squeeze(-1)

    # 2nd-order critically-damped jerk-limited base filter: eliminates roll rocking & chatter
    raw_twist = (action[:, :3] * base_rate + wb_rates[:, :3]).clamp(-base_rate, base_rate)
    jerk = (
        (OMEGA_BASE**2) * (raw_twist - prev_base_cmd) - 2.0 * OMEGA_BASE * prev_base_acc
    ).clamp(-base_jerk, base_jerk)
    base_acc = (prev_base_acc + dt * jerk).clamp(-base_accel, base_accel)
    twist_raw = prev_base_cmd + dt * base_acc
    sat_hi = (twist_raw >= base_rate) & (base_acc > 0.0)
    sat_lo = (twist_raw <= -base_rate) & (base_acc < 0.0)
    twist = twist_raw.clamp(-base_rate, base_rate)
    base_acc = torch.where(sat_hi | sat_lo, 0.0, base_acc)

    rates = wb_rates[:, 3:].clone()
    h0 = home_q if home_q is not None else q.new_tensor(HOME)
    q_ref_waist = torch.stack(
        (
            torch.zeros(bsz, dtype=q.dtype, device=q.device),
            h0[1] + alpha,
            h0[2] - 2.0 * alpha,
            h0[3] + alpha,
            torch.zeros(bsz, dtype=q.dtype, device=q.device),
        ),
        dim=-1,
    )
    q_ref_head = torch.stack(
        (torch.zeros(bsz, dtype=q.dtype, device=q.device), -0.35 * crouch), dim=-1
    )
    rates[:, :5] = 8.0 * (q_ref_waist - q[:, :5])
    rates[:, -2:] = 5.0 * (q_ref_head - q[:, -2:])

    ratio = rates / joint_rate
    arm_scale = ratio[:, 5:20].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
    ratio = torch.cat(
        (
            ratio[:, :5].clamp(-1.0, 1.0),
            ratio[:, 5:20] / arm_scale,
            ratio[:, 20:].clamp(-1.0, 1.0),
        ),
        dim=-1,
    )

    lead = LEAD_TIME * joint_rate
    raw_target = (q + lead * ratio.clamp(-1.0, 1.0)).clamp(low, high)
    margin = (0.05 * (high - low)).clamp(max=WBC_PROFILE.position_margin)
    raw_target = torch.where(
        ratio.abs() > 1e-7, raw_target.clamp(low + margin, high - margin), raw_target
    )
    ema_target = prev_q_cmd + JOINT_SMOOTH_ALPHA * (raw_target - prev_q_cmd)
    slew_q = dt * joint_rate
    target = ema_target.clamp(prev_q_cmd - slew_q, prev_q_cmd + slew_q)
    target = target.clamp(q - lead, q + lead).clamp(low, high)
    return target, twist, base_acc, crouch, crouch_vel


def coupled_base_assist_prior_torch(
    obs: torch.Tensor,
    action: torch.Tensor,
    home_hands: torch.Tensor,
    hand_offset: torch.Tensor,
    base_rate: torch.Tensor,
) -> torch.Tensor:
    """Analytical world-model approximation of coupled WBC base participation (normalized)."""
    hands_body = obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + home_hands[None]
    u_hands = action[:, 3:9].clamp(-1.0, 1.0).reshape(-1, 2, 3)
    goal_offset = u_hands * hand_offset[None, None]
    mean_off_x = 0.5 * (goal_offset[:, 0, 0] + goal_offset[:, 1, 0])
    mean_off_y = 0.5 * (goal_offset[:, 0, 1] + goal_offset[:, 1, 1])
    rx = torch.relu(mean_off_x - 0.04)
    ry = torch.relu(mean_off_y.abs() - 0.04) * (mean_off_x > -0.02).float()
    reach_mag = ((rx.square() + ry.square() + 1e-12).sqrt() - 1e-6).clamp(min=0.0)
    assist_gate = (reach_mag / 0.08).clamp(0.0, 1.0)
    goal_hands = home_hands[None] + goal_offset
    xyz_err = goal_hands - hands_body
    avg_xy = 0.5 * (xyz_err[:, 0, :2] + xyz_err[:, 1, :2])
    yaw_hint = 0.65 * (xyz_err[:, 0, 1] + xyz_err[:, 1, 1]) - 0.50 * (
        xyz_err[:, 0, 0] - xyz_err[:, 1, 0]
    )
    assist_phys = (
        torch.stack((0.72 * avg_xy[:, 0], 0.72 * avg_xy[:, 1], 0.35 * yaw_hint), dim=-1)
        * assist_gate[:, None]
    )
    return (assist_phys / base_rate[None]).clamp(-0.65, 0.65)


def _safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return (x.square().sum(dim=dim) + 1e-12).sqrt()


def _overhead_clearance_torch(obs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute overhead beam local offsets, clearance height, approach gate, and hit mask."""
    is_g = obs[:, 76] > 0.5
    rel_x = 0.05 - obs[:, 70]
    rel_y = -obs[:, 71]
    sin_oh = obs[:, 72]
    cos_oh = obs[:, 73] + 1.0
    lx = cos_oh * rel_x + sin_oh * rel_y
    ly = -sin_oh * rel_x + cos_oh * rel_y
    dx_oh = lx.abs() - (OVERHEAD_HALF_X + HEAD_RADIUS)
    dy_oh = ly.abs() - (OVERHEAD_HALF_Y + HEAD_RADIUS)
    c_head_z = (obs[:, 75] - obs[:, 74]) * 0.25
    oh_collided = is_g & (dx_oh <= 0.0) & (dy_oh <= 0.0) & (c_head_z <= 0.0)
    oh_gate = (
        is_g.float()
        * ((0.52 - dx_oh) / 0.40).clamp(0.0, 1.0)
        * (dy_oh < 0.0).float()
    )
    return {
        "is_g": is_g,
        "dx_oh": dx_oh,
        "dy_oh": dy_oh,
        "c_head_z": c_head_z,
        "oh_collided": oh_collided,
        "oh_gate": oh_gate,
    }


def safety_barrier_torch(obs: torch.Tensor, home_hands: torch.Tensor) -> torch.Tensor:
    """Analytic 3D obstacle clearance barrier evaluated on ego-centric predicted states."""
    hands_rel = obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + home_hands[None]
    obs1_rel = obs[:, 56:58]
    obs2_rel = obs[:, 68:70]
    oh = _overhead_clearance_torch(obs)
    is_g = oh["is_g"]

    c_base1 = _safe_norm(obs1_rel) - (BASE_RADIUS + OBS_RADIUS)
    c_hand1 = _safe_norm(hands_rel[:, :, :2] - obs1_rel[:, None, :]).amin(dim=-1) - (
        HAND_RADIUS + OBS_RADIUS
    )
    c_base2 = torch.where(is_g, _safe_norm(obs2_rel) - (BASE_RADIUS + OBS_RADIUS), 99.0)
    c_hand2 = torch.where(
        is_g,
        _safe_norm(hands_rel[:, :, :2] - obs2_rel[:, None, :]).amin(dim=-1)
        - (HAND_RADIUS + OBS_RADIUS),
        99.0,
    )
    c_base = torch.minimum(c_base1, c_base2)
    c_hand = torch.minimum(c_hand1, c_hand2)
    collided = (c_base <= 0.0) | (c_hand <= 0.0) | oh["oh_collided"]
    return (
        2.0 * (torch.relu(0.12 - c_base) / 0.12).square()
        + 2.4 * (torch.relu(0.18 - c_hand) / 0.18).square()
        + 2.4 * oh["oh_gate"] * (torch.relu(0.07 - oh["c_head_z"]) / 0.07).square()
        + 2.5 * oh["oh_collided"].float()
        + 2.0 * collided.float()
    )


def stability_power_metrics_torch(
    prev_obs: torch.Tensor,
    obs: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    base_rate: torch.Tensor,
    *,
    prev2_action: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute CoM excursion, ZMP tip-over, roll sway, 2nd-order action jerk, and cost."""
    if prev2_action is None:
        prev2_action = prev_action
    v_prev = prev_obs[:, 44:47] * base_rate[None]
    v_next = obs[:, 44:47] * base_rate[None]
    a_lin = (v_next[:, :2] - v_prev[:, :2]) / DT
    wz = v_next[:, 2]
    a_cent = torch.stack((-wz * v_next[:, 1], wz * v_next[:, 0]), dim=-1)
    a_inert = a_lin + a_cent
    base_accel_mps2 = _safe_norm(a_inert)
    yaw_acc = (wz - v_prev[:, 2]).abs() / DT

    com_xy_shift = obs[:, 64:66] * 0.1
    com_shift_m = _safe_norm(com_xy_shift)
    zmp_xy = com_xy_shift - (COM_HEIGHT / GRAVITY) * a_inert
    zmp_shift_m = _safe_norm(zmp_xy)

    waist_sway = _safe_norm(obs[:, 22:28])
    roll_sway_deg = torch.rad2deg(torch.maximum(obs[:, 0].abs(), obs[:, 4].abs()) * JOINT_SCALE)
    action_jerk = (action[:, :3] - 2.0 * prev_action[:, :3] + prev2_action[:, :3]).square().sum(
        dim=-1
    ).add(1e-12).sqrt()

    surrogate_power = (
        0.05 * obs[:, 44:47].square().sum(dim=-1)
        + 0.04 * obs[:, 22:44].square().mean(dim=-1)
        + 0.08 * obs[:, 22:28].square().mean(dim=-1)
        + 0.03 * obs[:, 0:6].square().mean(dim=-1)
        + 0.02 * action.square().mean(dim=-1)
        + 0.025 * obs[:, 75].square()
    )
    slew_cost = (
        0.22 * (action[:, :3] - prev_action[:, :3]).square().sum(dim=-1)
        + 0.07 * (action[:, 3:] - prev_action[:, 3:]).square().mean(dim=-1)
    )
    jerk_cost = (
        0.20 * (action[:, :3] - 2.0 * prev_action[:, :3] + prev2_action[:, :3]).square().sum(dim=-1)
        + 0.08
        * (action[:, 3:] - 2.0 * prev_action[:, 3:] + prev2_action[:, 3:]).square().mean(dim=-1)
    )
    roll_pen = 0.25 * (obs[:, 0].square() + obs[:, 4].square())
    instability_cost = (
        0.15 * (com_shift_m / 0.030).square()
        + 0.55 * (torch.relu(com_shift_m - 0.028) / 0.025).clamp(max=2.0).square()
        + 0.15 * (zmp_shift_m / 0.040).square()
        + 0.55 * (torch.relu(zmp_shift_m - 0.035) / 0.030).clamp(max=2.0).square()
        + 0.10 * a_inert.square().sum(dim=-1)
        + 0.14 * _safe_norm(v_next[:, :2]) * wz.abs()
        + 0.025 * yaw_acc.square()
        + roll_pen
        + surrogate_power
        + slew_cost
        + jerk_cost
    )
    return {
        "instability_cost": instability_cost,
        "com_shift_m": com_shift_m,
        "zmp_shift_m": zmp_shift_m,
        "base_accel_mps2": base_accel_mps2,
        "waist_sway": waist_sway,
        "roll_sway_deg": roll_sway_deg,
        "action_jerk": action_jerk,
    }


def compute_reward_and_metrics(
    prev_dist: torch.Tensor,
    obs: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    home_hands: torch.Tensor,
    *,
    prev_obs: torch.Tensor | None = None,
    prev2_action: torch.Tensor | None = None,
    base_rate: torch.Tensor | None = None,
    power_watts: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Shared ego-centric 3D reward and diagnostic metrics for CPU/GPU envs."""
    if prev_obs is None:
        prev_obs = obs
    if base_rate is None:
        base_rate = torch.as_tensor(BASE_RATE, dtype=obs.dtype, device=obs.device)

    q_norm = obs[:, :22]
    qd_norm = obs[:, 22:44]
    twist_norm = obs[:, 44:47]
    hands_body = obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + home_hands[None]
    goal_rel = obs[:, 53:56]
    obs_rel = obs[:, 56:58]
    box_rel = obs[:, 58:64]
    is_push = obs[:, 66]
    obs2_rel = obs[:, 68:70]

    oh = _overhead_clearance_torch(obs)
    is_g = oh["is_g"]
    oh_gate = oh["oh_gate"]
    c_head_z = oh["c_head_z"]

    d_nav = _safe_norm(goal_rel[:, :2])
    dyaw_nav = goal_rel[:, 2].abs()
    d_box = _safe_norm(box_rel[:, :2] - goal_rel[:, :2])
    task_dist = torch.where(is_push > 0.5, d_box, d_nav)
    progress = ((prev_dist - task_dist) / DT).clamp(-0.6, 0.6)

    sin_b = box_rel[:, 2]
    cos_b = box_rel[:, 3] + 1.0
    fwd_b = torch.stack((cos_b, sin_b), dim=-1)
    lat_b = torch.stack((-sin_b, cos_b), dim=-1)
    rear_center = box_rel[:, :2] - 0.16 * fwd_b
    pt_left = rear_center + 0.13 * lat_b
    pt_right = rear_center - 0.13 * lat_b
    d_engage = 0.5 * (
        _safe_norm(hands_body[:, 0, :2] - pt_left)
        + _safe_norm(hands_body[:, 1, :2] - pt_right)
    ) + 0.5 * (
        (hands_body[:, 0, 2] - BOX_Z).abs() + (hands_body[:, 1, 2] - BOX_Z).abs()
    )

    c_base1 = _safe_norm(obs_rel) - (BASE_RADIUS + OBS_RADIUS)
    c_hand1 = _safe_norm(hands_body[:, :, :2] - obs_rel[:, None, :]).amin(dim=-1) - (
        HAND_RADIUS + OBS_RADIUS
    )
    c_base2 = torch.where(is_g, _safe_norm(obs2_rel) - (BASE_RADIUS + OBS_RADIUS), 99.0)
    c_hand2 = torch.where(
        is_g,
        _safe_norm(hands_body[:, :, :2] - obs2_rel[:, None, :]).amin(dim=-1)
        - (HAND_RADIUS + OBS_RADIUS),
        99.0,
    )
    c_base = torch.minimum(c_base1, c_base2)
    c_hand = torch.minimum(c_hand1, c_hand2)
    collided = (c_base <= 0.0) | (c_hand <= 0.0) | oh["oh_collided"]

    use_obs2 = is_g & (obs_rel[:, 0] < -0.06)
    active_obs = torch.where(use_obs2[:, None], obs2_rel, obs_rel)
    c_active = torch.where(use_obs2, c_base2, c_base1)
    c_hand_act = torch.where(use_obs2, c_hand2, c_hand1)
    tri = (obs2_rel[:, 0] - obs_rel[:, 0]) * (goal_rel[:, 1] - obs_rel[:, 1]) - (
        obs2_rel[:, 1] - obs_rel[:, 1]
    ) * (goal_rel[:, 0] - obs_rel[:, 0])
    side_nav = torch.where(
        goal_rel[:, 0] * obs_rel[:, 1] - goal_rel[:, 1] * obs_rel[:, 0] >= 0.0, -1.0, 1.0
    )
    side_g1 = torch.where(tri >= 0.0, -1.0, 1.0)
    pass_side = torch.where(is_g, torch.where(use_obs2, -side_g1, side_g1), side_nav)
    blocking = (
        (active_obs[:, 0] > -0.06)
        & (active_obs[:, 0] < goal_rel[:, 0] - 0.08)
        & ((c_active < 0.40) | (c_hand_act < 0.30))
    ).float()
    tuck_x = -0.5 * (action[:, 3].clamp(max=0.0) + action[:, 6].clamp(max=0.0))
    tuck_y = 0.5 * (-action[:, 4].clamp(max=0.0) + action[:, 7].clamp(min=0.0))
    tuck_bonus = 0.65 * tuck_x + 0.35 * tuck_y
    bypass_bonus = blocking * (0.65 * pass_side * action[:, 1] + 0.55 * tuck_bonus)

    duck_align = 0.55 * oh_gate * ((c_head_z + 0.16) / 0.24).clamp(0.0, 1.0)
    crouch_posture_pen = 0.20 * (1.0 - oh_gate) * (
        obs[:, 75].square() + action[:, 9].clamp(min=0.0).square()
    )

    v_speed = _safe_norm(twist_norm[:, :2] * base_rate[None, :2])
    wz_abs = (twist_norm[:, 2] * base_rate[2]).abs()
    qd_rms = (qd_norm.square().mean(dim=-1) + 1e-12).sqrt()
    settle_idle = torch.exp(-4.5 * (v_speed + 0.4 * wz_abs + 0.3 * qd_rms))

    in_goal_nav = ((d_nav <= 0.12) & (dyaw_nav <= 0.22)).float()
    nav_rew = (
        -1.60 * d_nav
        + 2.40 * torch.exp(-3.5 * d_nav)
        + 2.00 * torch.exp(-12.0 * d_nav)
        - 1.80 * dyaw_nav
        + 1.20 * torch.exp(-6.0 * dyaw_nav)
        + 3.60 * progress
        + bypass_bonus
        + duck_align
        - crouch_posture_pen
        + in_goal_nav * (2.50 + 0.75 * settle_idle)
        + 0.08 * torch.exp(-1.8 * _safe_norm(q_norm) / math.sqrt(22.0))
    )
    in_goal_push = (d_box <= 0.12).float()
    need_push = ((d_box - 0.06) / 0.10).clamp(0.0, 1.0)
    push_vec = goal_rel[:, :2] - box_rel[:, :2]
    push_heading = torch.atan2(push_vec[:, 1], push_vec[:, 0].clamp(min=-1.0))
    heading_pen = need_push * push_heading.abs() * 0.25
    push_rew = (
        need_push * (0.85 * torch.exp(-4.0 * d_engage) - 0.45 * d_engage)
        + 1.60 * torch.exp(-2.5 * d_box)
        + 1.30 * torch.exp(-9.0 * d_box)
        + 3.8 * progress
        + in_goal_push * (1.80 + 0.75 * settle_idle)
        - heading_pen
        - crouch_posture_pen
    )

    obs_pen = (
        2.4 * (torch.relu(0.15 - c_base) / 0.15).square()
        + 2.4 * (torch.relu(0.18 - c_hand) / 0.18).square()
        + 2.8 * oh_gate * (torch.relu(0.08 - c_head_z) / 0.08).square()
        + 2.5 * collided.float()
    )

    stab = stability_power_metrics_torch(
        prev_obs, obs, action, prev_action, base_rate, prev2_action=prev2_action
    )
    if power_watts is None:
        power_watts = (
            8.0 * twist_norm.square().sum(dim=-1)
            + 12.0 * qd_norm.square().mean(dim=-1)
            + 6.0 * action.square().mean(dim=-1)
            + 6.5 * obs[:, 75].square()
        )
    power_pen = 0.004 * power_watts.clamp(max=80.0)
    task_rew = torch.where(is_push > 0.5, push_rew, nav_rew)
    reward = task_rew - obs_pen - stab["instability_cost"] - power_pen
    crouch_drop_m = 0.25 * obs[:, 75]
    head_top_z = STANDING_TOP_Z - crouch_drop_m
    return {
        "reward": reward,
        "task_dist": task_dist,
        "collided": collided,
        "d_nav": d_nav,
        "dyaw_nav": dyaw_nav,
        "d_box": d_box,
        "com_shift_m": stab["com_shift_m"],
        "zmp_shift_m": stab["zmp_shift_m"],
        "base_accel_mps2": stab["base_accel_mps2"],
        "waist_sway": stab["waist_sway"],
        "roll_sway_deg": stab["roll_sway_deg"],
        "action_jerk": stab["action_jerk"],
        "crouch_drop_m": crouch_drop_m,
        "head_top_z": head_top_z,
        "is_gauntlet": obs[:, 76],
        "power_watts": power_watts,
    }


def analytical_step_reward_torch(
    obs: torch.Tensor,
    action: torch.Tensor,
    next_obs: torch.Tensor,
    home_hands: torch.Tensor,
    prev_action: torch.Tensor | None = None,
    prev2_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute step reward analytically from (obs, action, next_obs, prev_action, prev2_action)."""
    prev_d_nav = obs[:, 53:55].norm(dim=-1)
    prev_d_box = (obs[:, 58:60] - obs[:, 53:55]).norm(dim=-1)
    prev_dist = torch.where(obs[:, 66] > 0.5, prev_d_box, prev_d_nav)
    p_act = action if prev_action is None else prev_action
    p2_act = p_act if prev2_action is None else prev2_action
    return compute_reward_and_metrics(
        prev_dist,
        next_obs,
        action,
        p_act,
        home_hands,
        prev_obs=obs,
        prev2_action=p2_act,
    )["reward"]


def _reactive_wbc_torch(obs: torch.Tensor, home_hands: torch.Tensor) -> torch.Tensor:
    is_push = obs[:, 66] > 0.5
    is_gauntlet = obs[:, 76] > 0.5
    goal_rel = obs[:, 53:56]
    obs_rel = obs[:, 56:58]
    obs2_rel = obs[:, 68:70]
    box_rel = obs[:, 58:64]

    # Navigation reactive: goal attraction + potential-field swirl + arm tuck (no 3D duck).
    d_obs = obs_rel.norm(dim=-1).clamp(min=1e-4)
    obs_dir = obs_rel / d_obs[:, None]
    d_obs2 = obs2_rel.norm(dim=-1).clamp(min=1e-4)
    obs2_dir = obs2_rel / d_obs2[:, None]
    use_second = is_gauntlet & (obs_rel[:, 0] < -0.06) & (d_obs2 < d_obs + 0.15)
    act_obs = torch.where(use_second[:, None], obs2_rel, obs_rel)

    cross = goal_rel[:, 0] * act_obs[:, 1] - goal_rel[:, 1] * act_obs[:, 0]
    side = torch.where(cross >= 0.0, -1.0, 1.0)
    repel1 = torch.where(
        (d_obs < 0.78) & (obs_rel[:, 0] > -0.15),
        ((0.78 - d_obs) / 0.30).clamp(0.0, 1.8),
        0.0,
    )
    repel2 = torch.where(
        is_gauntlet & (d_obs2 < 0.78) & (obs2_rel[:, 0] > -0.15),
        ((0.78 - d_obs2) / 0.30).clamp(0.0, 1.8),
        0.0,
    )
    tang1 = torch.stack((-obs_dir[:, 1] * side, obs_dir[:, 0] * side), dim=-1)
    tang2 = torch.stack((-obs2_dir[:, 1] * side, obs2_dir[:, 0] * side), dim=-1)
    nav_vel_xy = (
        goal_rel[:, :2] * 1.15
        + repel1[:, None] * (-0.95 * obs_dir + 0.90 * tang1)
        + repel2[:, None] * (-0.95 * obs2_dir + 0.90 * tang2)
    )
    far = goal_rel[:, :2].norm(dim=-1) > 0.25
    heading_err = torch.atan2(nav_vel_xy[:, 1], nav_vel_xy[:, 0].clamp(min=0.12))
    nav_wz = torch.where(far, heading_err * 1.4, goal_rel[:, 2] * 1.5)
    d_min = torch.where(is_gauntlet, torch.minimum(d_obs, d_obs2), d_obs)
    tuck = ((0.82 - d_min) / 0.35).clamp(0.0, 1.0)
    nav_hands = torch.zeros((len(obs), 2, 3), dtype=obs.dtype, device=obs.device)
    nav_hands[:, :, 0] = -0.65 * tuck[:, None]
    nav_hands[:, :, 1] = 0.35 * side[:, None] * tuck[:, None]
    nav_hands[:, :, 2] = 0.20 * tuck[:, None]

    # Push reactive controller: drive behind box along box->goal vector and settle gently.
    sin_b = box_rel[:, 2]
    cos_b = box_rel[:, 3] + 1.0
    push_vec = goal_rel[:, :2] - box_rel[:, :2]
    push_dist = push_vec.norm(dim=-1).clamp(min=1e-4)
    push_dir = push_vec / push_dist[:, None]
    settle = ((push_dist - 0.03) / 0.12).clamp(0.0, 1.0)
    standoff = box_rel[:, :2] - 0.50 * push_dir
    push_obs_repel = torch.where(d_obs < 0.70, (0.70 - d_obs) / 0.30, 0.0)
    push_vel_xy = settle[:, None] * (standoff * 1.25) + push_obs_repel[:, None] * (-0.65 * obs_dir)
    push_wz = settle * torch.atan2(push_dir[:, 1], push_dir[:, 0].clamp(min=0.10)) * 1.3

    fwd_b = torch.stack((cos_b, sin_b), dim=-1)
    lat_b = torch.stack((-sin_b, cos_b), dim=-1)
    engaged = (box_rel[:, 0] < 0.72) & (box_rel[:, 1].abs() < 0.24)
    lead_push = settle * torch.where(engaged, 0.08, 0.0)
    rear_center = box_rel[:, :2] - 0.16 * fwd_b + lead_push[:, None] * push_dir
    target_l = torch.cat(
        (rear_center + 0.13 * lat_b, torch.full((len(obs), 1), BOX_Z, device=obs.device)), dim=-1
    )
    target_r = torch.cat(
        (rear_center - 0.13 * lat_b, torch.full((len(obs), 1), BOX_Z, device=obs.device)), dim=-1
    )
    hand_off = torch.as_tensor(HAND_OFFSET, dtype=obs.dtype, device=obs.device)
    push_hands = (
        (torch.stack((target_l, target_r), dim=1) - home_hands[None]) / hand_off[None, None]
    )
    push_hands = settle[:, None, None] * push_hands

    base_rate = torch.as_tensor(BASE_RATE, dtype=obs.dtype, device=obs.device)
    crouch_zero = torch.zeros((len(obs), 1), dtype=obs.dtype, device=obs.device)
    nav_u = torch.cat(
        (torch.stack((nav_vel_xy[:, 0], nav_vel_xy[:, 1], nav_wz), dim=-1) / base_rate,
         nav_hands.reshape(-1, 6), crouch_zero),
        dim=-1,
    )
    push_u = torch.cat(
        (torch.stack((push_vel_xy[:, 0], push_vel_xy[:, 1], push_wz), dim=-1) / base_rate,
         push_hands.reshape(-1, 6), crouch_zero),
        dim=-1,
    )
    return torch.where(is_push[:, None], push_u, nav_u).clamp(-1.0, 1.0)


def reactive_wbc_action(
    obs: torch.Tensor | np.ndarray,
    home_hands: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor | np.ndarray:
    """Compute pure analytical reactive WBC 9-D action for navigation and box pushing."""
    is_numpy = not isinstance(obs, torch.Tensor)
    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    single = obs_t.ndim == 1
    if single:
        obs_t = obs_t.unsqueeze(0)
    if home_hands is None:
        hh = torch.tensor(
            [[0.4082, 0.1862, 0.9295], [0.4082, -0.1862, 0.9295]],
            dtype=obs_t.dtype,
            device=obs_t.device,
        )
    else:
        hh = torch.as_tensor(home_hands, dtype=obs_t.dtype, device=obs_t.device)
    out = _reactive_wbc_torch(obs_t, hh)
    if single:
        out = out.squeeze(0)
    return out.cpu().numpy() if is_numpy else out


class _BaseMbrlEnv:
    """Shared state, scenario bank, observation, and WBC metadata for CPU/Warp envs."""

    def __init__(self, robot: LunaModel, scenarios: dict[str, np.ndarray], count: int,
                 device: torch.device):
        self.robot = robot
        self.scenarios = scenarios
        self.count = count
        self.device = device
        self.cpu_model = mbrl_model(robot)
        home_hands, home_rots, home_com_xy = _compute_home_geometry(robot)

        self.home_q = torch.as_tensor(HOME, dtype=torch.float32, device=device)
        self.home_hands = torch.as_tensor(home_hands, dtype=torch.float32, device=device)
        self.home_rots = torch.as_tensor(home_rots, dtype=torch.float32, device=device)
        self.home_com_xy = torch.as_tensor(home_com_xy, dtype=torch.float32, device=device)
        self.bounds = torch.as_tensor(robot.bounds, dtype=torch.float32, device=device)
        self.joint_rate = torch.as_tensor(MBRL_JOINT_RATE, dtype=torch.float32, device=device)
        self.base_rate = torch.as_tensor(BASE_RATE, dtype=torch.float32, device=device)
        self.base_accel = torch.as_tensor(BASE_ACCEL, dtype=torch.float32, device=device)
        self.base_jerk = torch.as_tensor(BASE_JERK, dtype=torch.float32, device=device)
        self.hand_offset = torch.as_tensor(HAND_OFFSET, dtype=torch.float32, device=device)
        self.head_col_offset = torch.tensor(HEAD_COL_OFFSET, dtype=torch.float32, device=device)
        chain_t = torch.as_tensor(robot.chain.astype(np.float32), device=device)
        self.chain = chain_t[None, :, :, None]

        w = WBC_PROFILE.rotation_weight
        self.wbc_weights_ext = torch.tensor(
            [1, 1, 1, w, w, w] * 2 + [COM_WBC_WEIGHT, COM_WBC_WEIGHT],
            dtype=torch.float32,
            device=device,
        )
        self.wbc_freedom_ext = torch.tensor(
            list(BASE_ASSIST_FREEDOM) + list(WAIST_FREEDOM_VEC) + [1.0] * 14 + [0.0] * 2,
            dtype=torch.float32,
            device=device,
        )[None, :, None]
        self.wbc_reg_ext = torch.eye(14, dtype=torch.float32, device=device) * WBC_PROFILE.damping

        self.sc_is_push = torch.as_tensor(scenarios["is_push"], dtype=torch.float32, device=device)
        self.sc_is_gauntlet = torch.as_tensor(
            scenarios["is_gauntlet"], dtype=torch.float32, device=device
        )
        self.sc_init_base = torch.as_tensor(scenarios["init_base"], dtype=torch.float32,
                                            device=device)
        self.sc_goal_pose = torch.as_tensor(scenarios["goal_pose"], dtype=torch.float32,
                                            device=device)
        self.sc_obs_xy = torch.as_tensor(scenarios["obs_xy"], dtype=torch.float32, device=device)
        self.sc_obs2_xy = torch.as_tensor(scenarios["obs2_xy"], dtype=torch.float32, device=device)
        self.sc_overhead_pose = torch.as_tensor(
            scenarios["overhead_pose"], dtype=torch.float32, device=device
        )
        self.sc_init_box = torch.as_tensor(scenarios["init_box"], dtype=torch.float32,
                                           device=device)

        self.joint_q_idx = [int(self.cpu_model.joint(n).qposadr[0]) for n in JOINTS]
        self.joint_v_idx = [int(self.cpu_model.joint(n).dofadr[0]) for n in JOINTS]
        self.base_q_idx = [int(self.cpu_model.joint(n).qposadr[0]) for n in BASE_JOINTS]
        self.base_v_idx = [int(self.cpu_model.joint(n).dofadr[0]) for n in BASE_JOINTS]
        self.box_q_idx = [int(self.cpu_model.joint(n).qposadr[0]) for n in BOX_JOINTS]
        self.box_v_idx = [int(self.cpu_model.joint(n).dofadr[0]) for n in BOX_JOINTS]
        self.joint_act_idx = [self.cpu_model.actuator(n).id for n in JOINTS]
        self.base_act_idx = [self.cpu_model.actuator(n).id for n in BASE_JOINTS]
        self.chassis_id = self.cpu_model.body("base_link").id
        self.head_id = self.cpu_model.body("Head_J2_Link").id
        self.hand_ids = [self.cpu_model.body(n).id for n in ("flange_L", "flange_R")]
        self.obs1_mocap = int(self.cpu_model.body("obstacle").mocapid[0])
        self.obs2_mocap = int(self.cpu_model.body("obstacle2").mocapid[0])
        self.oh_mocap = int(self.cpu_model.body("overhead").mocapid[0])
        self.joint_ids = [self.cpu_model.joint(n).id for n in JOINTS]
        self.jnt_body_ids = [int(self.cpu_model.jnt_bodyid[j]) for j in self.joint_ids]
        tot_mass = float(self.cpu_model.body_subtreemass[self.chassis_id])
        sub_ratio = self.cpu_model.body_subtreemass[self.jnt_body_ids] / max(tot_mass, 1e-6)
        self.sub_mass_ratio = torch.as_tensor(sub_ratio, dtype=torch.float32, device=device)

        self.is_push = torch.zeros(count, dtype=torch.float32, device=device)
        self.is_gauntlet = torch.zeros(count, dtype=torch.float32, device=device)
        self.goal_pose = torch.zeros((count, 3), dtype=torch.float32, device=device)
        self.obs_xy = torch.zeros((count, 2), dtype=torch.float32, device=device)
        self.obs2_xy = torch.zeros((count, 2), dtype=torch.float32, device=device)
        self.overhead_pose = torch.zeros((count, 4), dtype=torch.float32, device=device)
        self.age = torch.zeros(count, dtype=torch.long, device=device)
        self.prev_q_cmd = torch.zeros((count, 22), dtype=torch.float32, device=device)
        self.prev_base_cmd = torch.zeros((count, 3), dtype=torch.float32, device=device)
        self.prev_base_acc = torch.zeros((count, 3), dtype=torch.float32, device=device)
        self.prev_crouch = torch.zeros(count, dtype=torch.float32, device=device)
        self.prev_crouch_vel = torch.zeros(count, dtype=torch.float32, device=device)
        self.prev_action = torch.zeros((count, ACTION_DIM), dtype=torch.float32, device=device)
        self.prev2_action = torch.zeros((count, ACTION_DIM), dtype=torch.float32, device=device)
        self.prev_dist = torch.zeros(count, dtype=torch.float32, device=device)
        self.ever_collided = torch.zeros(count, dtype=torch.bool, device=device)
        self.servo_gain = torch.ones((count, 1), dtype=torch.float32, device=device)
        self.action_delay = torch.zeros((count, 1), dtype=torch.bool, device=device)
        self.obs = torch.zeros((count, OBS_DIM), dtype=torch.float32, device=device)
        self.prev_obs = torch.zeros((count, OBS_DIM), dtype=torch.float32, device=device)

    def split_indices(self, split: int) -> np.ndarray:
        return np.flatnonzero(self.scenarios["split"] == split)

    def sample_split(self, split: int, count: int | None = None,
                     rng: np.random.Generator | None = None) -> torch.Tensor:
        pool = self.split_indices(split)
        n = self.count if count is None else count
        if rng is None:
            idx = np.random.default_rng().integers(0, len(pool), size=n)
        else:
            idx = rng.integers(0, len(pool), size=n)
        return torch.as_tensor(pool[idx], dtype=torch.long, device=self.device)

    def _assemble_obs(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        base_pos: torch.Tensor,
        base_vel_w: torch.Tensor,
        box_pos: torch.Tensor,
        box_vel_w: torch.Tensor,
        hands_body: torch.Tensor,
        com_body_xy: torch.Tensor,
        head_top_z: torch.Tensor,
    ) -> torch.Tensor:
        yaw = base_pos[:, 2]
        base_twist_b = rotate_xy_torch(base_vel_w[:, :2], -yaw)
        base_twist = torch.cat((base_twist_b, base_vel_w[:, 2:3]), dim=-1)
        goal_rel_xy = rotate_xy_torch(self.goal_pose[:, :2] - base_pos[:, :2], -yaw)
        goal_rel = torch.cat(
            (goal_rel_xy, wrap_angle_torch(self.goal_pose[:, 2] - yaw)[:, None]), dim=-1
        )
        obs_rel = rotate_xy_torch(self.obs_xy - base_pos[:, :2], -yaw)
        box_rel_xy = rotate_xy_torch(box_pos[:, :2] - base_pos[:, :2], -yaw)
        box_rel_yaw = wrap_angle_torch(box_pos[:, 2] - yaw)
        box_v_b = rotate_xy_torch(box_vel_w[:, :2], -yaw)
        box_rel = self.is_push[:, None] * torch.cat(
            (
                box_rel_xy,
                torch.sin(box_rel_yaw)[:, None],
                (torch.cos(box_rel_yaw) - 1.0)[:, None],
                box_v_b,
            ),
            dim=-1,
        )
        com_rel = (com_body_xy - self.home_com_xy[None]) * 10.0
        rem = ((EPISODE - self.age).float() / float(EPISODE))[:, None]
        flags = torch.cat((self.is_push[:, None], rem), dim=-1)

        obs2_rel = self.is_gauntlet[:, None] * rotate_xy_torch(
            self.obs2_xy - base_pos[:, :2], -yaw
        )
        oh_rel_xy = self.is_gauntlet[:, None] * rotate_xy_torch(
            self.overhead_pose[:, :2] - base_pos[:, :2], -yaw
        )
        oh_yaw_rel = wrap_angle_torch(self.overhead_pose[:, 2] - yaw)
        oh_rot = self.is_gauntlet[:, None] * torch.stack(
            (torch.sin(oh_yaw_rel), torch.cos(oh_yaw_rel) - 1.0), dim=-1
        )
        oh_z_ref = self.is_gauntlet[:, None] * (
            (STANDING_TOP_Z - self.overhead_pose[:, 3:4]) * 4.0
        )
        head_drop_norm = (STANDING_TOP_Z - head_top_z[:, None]) * 4.0
        gauntlet_flag = self.is_gauntlet[:, None]

        obs = torch.cat(
            (
                (q - self.home_q[None]) / JOINT_SCALE,
                qd / self.joint_rate[None],
                base_twist / self.base_rate[None],
                ((hands_body - self.home_hands[None]) * 2.0).reshape(-1, 6),
                goal_rel,
                obs_rel,
                box_rel,
                com_rel,
                flags,
                obs2_rel,
                oh_rel_xy,
                oh_rot,
                oh_z_ref,
                head_drop_norm,
                gauntlet_flag,
            ),
            dim=-1,
        )
        return obs.clamp(-6.0, 6.0)

    def _init_dist(self, obs: torch.Tensor) -> torch.Tensor:
        d_nav = obs[:, 53:55].norm(dim=-1)
        d_box = (obs[:, 58:60] - obs[:, 53:55]).norm(dim=-1)
        return torch.where(obs[:, 66] > 0.5, d_box, d_nav)


class CpuLunaMbrlEnv(_BaseMbrlEnv):
    """CPU reference MuJoCo environment matching WarpLunaMbrlEnv step-for-step."""

    def __init__(self, robot: LunaModel, scenarios: dict[str, np.ndarray], count: int = 1):
        super().__init__(robot, scenarios, count, torch.device("cpu"))
        self.datas = [mujoco.MjData(self.cpu_model) for _ in range(count)]

    def _extract_state(self):
        n = self.count
        q = np.empty((n, 22), dtype=np.float32)
        qd = np.empty((n, 22), dtype=np.float32)
        base_pos = np.empty((n, 3), dtype=np.float32)
        base_vel = np.empty((n, 3), dtype=np.float32)
        box_pos = np.empty((n, 3), dtype=np.float32)
        box_vel = np.empty((n, 3), dtype=np.float32)
        hands_body = np.empty((n, 2, 3), dtype=np.float32)
        rots_body = np.empty((n, 2, 3, 3), dtype=np.float32)
        axes_body = np.empty((n, 22, 3), dtype=np.float32)
        anchors_body = np.empty((n, 22, 3), dtype=np.float32)
        com_body_xy = np.empty((n, 2), dtype=np.float32)
        sub_com_body = np.empty((n, 22, 3), dtype=np.float32)
        head_top_z = np.empty(n, dtype=np.float32)
        f_joints = np.empty((n, 22), dtype=np.float32)
        f_base = np.empty((n, 3), dtype=np.float32)
        head_off = np.array(HEAD_COL_OFFSET, dtype=np.float32)

        for i, data in enumerate(self.datas):
            mujoco.mj_kinematics(self.cpu_model, data)
            mujoco.mj_comPos(self.cpu_model, data)
            q[i] = data.qpos[self.joint_q_idx]
            qd[i] = data.qvel[self.joint_v_idx]
            base_pos[i] = data.qpos[self.base_q_idx]
            base_vel[i] = data.qvel[self.base_v_idx]
            box_pos[i] = data.qpos[self.box_q_idx]
            box_vel[i] = data.qvel[self.box_v_idx]
            f_joints[i] = data.actuator_force[self.joint_act_idx]
            f_base[i] = data.actuator_force[self.base_act_idx]

            root = data.xpos[self.chassis_id]
            rot = data.xmat[self.chassis_id].reshape(3, 3)
            hands_body[i] = (data.xpos[self.hand_ids] - root) @ rot
            rots_body[i] = rot.T[None] @ data.xmat[self.hand_ids].reshape(2, 3, 3)
            axes_body[i] = data.xaxis[self.joint_v_idx] @ rot
            anchors_body[i] = (data.xanchor[self.joint_v_idx] - root) @ rot
            com_body_xy[i] = ((data.subtree_com[self.chassis_id] - root) @ rot)[:2]
            sub_com_body[i] = (data.subtree_com[self.jnt_body_ids] - root) @ rot
            head_c = data.xpos[self.head_id] + data.xmat[self.head_id].reshape(3, 3) @ head_off
            head_top_z[i] = float(head_c[2] + HEAD_RADIUS)

        f_j = torch.from_numpy(f_joints)
        f_b = torch.from_numpy(f_base)
        qd_t = torch.from_numpy(qd)
        bv_t = torch.from_numpy(base_vel)
        head_top_t = torch.from_numpy(head_top_z)
        head_drop = (STANDING_TOP_Z - head_top_t).clamp(min=0.0) * 4.0
        power_watts = (
            torch.relu(f_j * qd_t).sum(dim=-1)
            + torch.relu(f_b * bv_t).sum(dim=-1)
            + 0.08 * f_j.square().sum(dim=-1)
            + 0.006 * f_b.square().sum(dim=-1)
            + 6.5 * head_drop.square()
        )

        return (
            torch.from_numpy(q),
            qd_t,
            torch.from_numpy(base_pos),
            bv_t,
            torch.from_numpy(box_pos),
            torch.from_numpy(box_vel),
            torch.from_numpy(hands_body),
            torch.from_numpy(rots_body),
            torch.from_numpy(axes_body),
            torch.from_numpy(anchors_body),
            torch.from_numpy(com_body_xy),
            torch.from_numpy(sub_com_body),
            head_top_t,
            power_watts,
        )

    def reset_where(
        self,
        mask: torch.Tensor,
        scenario_indices: torch.Tensor,
        *,
        randomize: bool = False,
        servo_shift: bool = False,
    ) -> torch.Tensor:
        mask_np = mask.cpu().numpy()
        idx_np = scenario_indices.cpu().numpy()
        for i in np.flatnonzero(mask_np):
            sc = int(idx_np[i])
            data = self.datas[i]
            mujoco.mj_resetData(self.cpu_model, data)
            q_init = HOME.copy()
            if randomize:
                q_init = np.clip(
                    q_init + np.random.normal(0.0, 0.03, size=22),
                    self.robot.bounds[:, 0] + 0.02,
                    self.robot.bounds[:, 1] - 0.02,
                )
            data.qpos[self.joint_q_idx] = q_init
            data.qpos[self.base_q_idx] = self.scenarios["init_base"][sc]
            data.qpos[self.box_q_idx] = self.scenarios["init_box"][sc]
            data.mocap_pos[self.obs1_mocap, :2] = self.scenarios["obs_xy"][sc]
            data.mocap_pos[self.obs1_mocap, 2] = 0.60
            if self.scenarios["is_gauntlet"][sc] > 0.5:
                data.mocap_pos[self.obs2_mocap, :2] = self.scenarios["obs2_xy"][sc]
                data.mocap_pos[self.obs2_mocap, 2] = 0.60
                oh = self.scenarios["overhead_pose"][sc]
                data.mocap_pos[self.oh_mocap] = [
                    float(oh[0]), float(oh[1]), float(oh[3] + OVERHEAD_HALF_Z)
                ]
                data.mocap_quat[self.oh_mocap] = [
                    math.cos(0.5 * float(oh[2])), 0.0, 0.0, math.sin(0.5 * float(oh[2]))
                ]
            else:
                data.mocap_pos[self.obs2_mocap] = [-10.0, 0.0, 0.60]
                data.mocap_pos[self.oh_mocap] = [-10.0, 0.0, 3.20]
                data.mocap_quat[self.oh_mocap] = [1.0, 0.0, 0.0, 0.0]
            data.ctrl[self.joint_act_idx] = q_init
            data.ctrl[self.base_act_idx] = 0.0
            mujoco.mj_forward(self.cpu_model, data)

        self.is_push[mask] = self.sc_is_push[scenario_indices][mask]
        self.is_gauntlet[mask] = self.sc_is_gauntlet[scenario_indices][mask]
        self.goal_pose[mask] = self.sc_goal_pose[scenario_indices][mask]
        self.obs_xy[mask] = self.sc_obs_xy[scenario_indices][mask]
        self.obs2_xy[mask] = self.sc_obs2_xy[scenario_indices][mask]
        self.overhead_pose[mask] = self.sc_overhead_pose[scenario_indices][mask]
        self.age[mask] = 0
        self.ever_collided[mask] = False
        self.prev_base_cmd[mask] = 0.0
        self.prev_base_acc[mask] = 0.0
        self.prev_crouch[mask] = 0.0
        self.prev_crouch_vel[mask] = 0.0
        self.prev_action[mask] = 0.0
        self.prev2_action[mask] = 0.0
        self.servo_gain[mask] = 1.0
        self.action_delay[mask] = False
        if randomize:
            self.servo_gain[mask] = 0.85 + 0.30 * torch.rand((int(mask.sum()), 1))
            self.action_delay[mask] = torch.rand((int(mask.sum()), 1)) < 0.16
        elif servo_shift:
            serial = torch.arange(self.count)[:, None]
            self.servo_gain[mask] = (0.85 + 0.30 * (serial % 17) / 16.0)[mask]
            self.action_delay[mask] = (serial % 2 == 0)[mask]

        (
            q, qd, base_pos, base_vel, box_pos, box_vel,
            hands, rots, axes, anchors, com_xy, sub_com, head_top_z, _,
        ) = self._extract_state()
        self.prev_q_cmd[mask] = q[mask]
        self._kin = (q, hands, rots, axes, anchors, com_xy, sub_com)
        self.obs = self._assemble_obs(
            q, qd, base_pos, base_vel, box_pos, box_vel, hands, com_xy, head_top_z
        )
        self.prev_obs[mask] = self.obs[mask]
        self.prev_dist[mask] = self._init_dist(self.obs)[mask]
        return self.obs

    def reset(
        self,
        scenario_indices: torch.Tensor,
        *,
        randomize: bool = False,
        servo_shift: bool = False,
    ) -> torch.Tensor:
        return self.reset_where(
            torch.ones(self.count, dtype=torch.bool),
            scenario_indices,
            randomize=randomize,
            servo_shift=servo_shift,
        )

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        action = torch.as_tensor(action, dtype=torch.float32).clamp(-1.0, 1.0)
        prev_obs = self.obs
        q, hands, rots, axes, anchors, com_xy, sub_com = self._kin
        q_target, base_twist, base_acc, crouch, crouch_vel = wbc_decode(
            q, self.prev_q_cmd, self.prev_base_cmd, action, hands, rots, axes, anchors,
            com_xy, sub_com, self.home_hands, self.home_rots, self.home_com_xy, self.chain,
            self.bounds, self.joint_rate, self.base_rate, self.base_accel, self.hand_offset,
            self.sub_mass_ratio, self.wbc_weights_ext, self.wbc_freedom_ext, self.wbc_reg_ext,
            home_q=self.home_q,
            prev_base_acc=self.prev_base_acc,
            prev_crouch=self.prev_crouch,
            prev_crouch_vel=self.prev_crouch_vel,
            base_jerk=self.base_jerk,
        )
        applied_q = torch.where(self.action_delay, self.prev_q_cmd, q_target)
        applied_q = (q + self.servo_gain * (applied_q - q)).clamp(
            self.bounds[:, 0], self.bounds[:, 1]
        )
        applied_base = torch.where(self.action_delay, self.prev_base_cmd, base_twist)

        yaw = torch.tensor([self.datas[i].qpos[self.base_q_idx[2]] for i in range(self.count)],
                           dtype=torch.float32)
        world_xy = rotate_xy_torch(applied_base[:, :2], yaw)
        ctrl_base = torch.cat((world_xy, applied_base[:, 2:3]), dim=-1).numpy()
        ctrl_q = applied_q.numpy()

        for i, data in enumerate(self.datas):
            data.ctrl[self.joint_act_idx] = ctrl_q[i]
            data.ctrl[self.base_act_idx] = ctrl_base[i]
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.cpu_model, data)

        self.age += 1
        self.prev_q_cmd = q_target
        self.prev_base_cmd = base_twist
        self.prev_base_acc = base_acc
        self.prev_crouch = crouch
        self.prev_crouch_vel = crouch_vel
        (
            q, qd, base_pos, base_vel, box_pos, box_vel,
            hands, rots, axes, anchors, com_xy, sub_com, head_top_z, power_watts,
        ) = self._extract_state()
        self._kin = (q, hands, rots, axes, anchors, com_xy, sub_com)
        self.obs = self._assemble_obs(
            q, qd, base_pos, base_vel, box_pos, box_vel, hands, com_xy, head_top_z
        )
        metrics = compute_reward_and_metrics(
            self.prev_dist, self.obs, action, self.prev_action, self.home_hands,
            prev_obs=prev_obs, prev2_action=self.prev2_action,
            base_rate=self.base_rate, power_watts=power_watts,
        )
        self.prev_obs = prev_obs
        self.prev_dist = metrics["task_dist"]
        self.prev2_action = self.prev_action
        self.prev_action = action
        self.ever_collided |= metrics["collided"]
        done = self.age >= EPISODE
        success = torch.where(
            self.is_push > 0.5,
            metrics["d_box"] <= 0.12,
            (metrics["d_nav"] <= 0.12) & (metrics["dyaw_nav"] <= 0.22),
        ) & (~self.ever_collided)
        info = {
            **metrics,
            "ever_collided": self.ever_collided.clone(),
            "success": success,
            "is_push": self.is_push.clone(),
        }
        return self.obs, metrics["reward"], done, info


class WarpLunaMbrlEnv(_BaseMbrlEnv):
    """CUDA-accelerated MuJoCo Warp environment for Luna 680 navigation and box pushing."""

    def __init__(
        self,
        robot: LunaModel,
        scenarios: dict[str, np.ndarray],
        count: int,
        device: torch.device,
    ):
        if device.type != "cuda":
            raise ValueError("WarpLunaMbrlEnv requires a CUDA device")
        import mujoco_warp as mjw
        import warp as wp

        super().__init__(robot, scenarios, count, device)
        self._mjw = mjw
        self._wp = wp
        wp.init()
        if not torch.cuda.current_stream(device).cuda_stream:
            torch.cuda.set_stream(torch.cuda.Stream(device=device))
        self.torch_stream = torch.cuda.current_stream(device)
        self.stream = wp.stream_from_torch(self.torch_stream)

        self._joint_q = torch.tensor(self.joint_q_idx, dtype=torch.long, device=device)
        self._joint_v = torch.tensor(self.joint_v_idx, dtype=torch.long, device=device)
        self._base_q = torch.tensor(self.base_q_idx, dtype=torch.long, device=device)
        self._base_v = torch.tensor(self.base_v_idx, dtype=torch.long, device=device)
        self._box_q = torch.tensor(self.box_q_idx, dtype=torch.long, device=device)
        self._box_v = torch.tensor(self.box_v_idx, dtype=torch.long, device=device)
        self._joint_act = torch.tensor(self.joint_act_idx, dtype=torch.long, device=device)
        self._base_act = torch.tensor(self.base_act_idx, dtype=torch.long, device=device)
        self._hand_ids_t = torch.tensor(self.hand_ids, dtype=torch.long, device=device)
        self._joint_ids_t = torch.tensor(self.joint_ids, dtype=torch.long, device=device)
        self._jnt_body_ids_t = torch.tensor(self.jnt_body_ids, dtype=torch.long, device=device)

        with wp.ScopedDevice(str(device)), wp.ScopedStream(self.stream):
            self.wp_model = mjw.put_model(self.cpu_model)
            self.wp_data = mjw.put_data(
                self.cpu_model, mujoco.MjData(self.cpu_model), nworld=count, nconmax=64, njmax=160
            )
            self.qpos = wp.to_torch(self.wp_data.qpos)
            self.qvel = wp.to_torch(self.wp_data.qvel)
            self.ctrl = wp.to_torch(self.wp_data.ctrl)
            self.actuator_force = wp.to_torch(self.wp_data.actuator_force)
            self.mocap_pos = wp.to_torch(self.wp_data.mocap_pos)
            self.mocap_quat = wp.to_torch(self.wp_data.mocap_quat)
            self.xpos = wp.to_torch(self.wp_data.xpos)
            self.xmat = wp.to_torch(self.wp_data.xmat).reshape(count, -1, 3, 3)
            self.xaxis = wp.to_torch(self.wp_data.xaxis)
            self.xanchor = wp.to_torch(self.wp_data.xanchor)
            self.subtree_com = wp.to_torch(self.wp_data.subtree_com)
            self.reset_mask = torch.ones(count, dtype=torch.bool, device=device)
            self.wp_reset_mask = wp.from_torch(self.reset_mask, dtype=wp.bool)

            self.qpos[:, self._joint_q] = self.home_q
            self.ctrl[:, self._joint_act] = self.home_q
            mjw.step(self.wp_model, self.wp_data)
            mjw.kinematics(self.wp_model, self.wp_data)
            mjw.com_pos(self.wp_model, self.wp_data)
            mjw.reset_data(self.wp_model, self.wp_data, self.wp_reset_mask)
            wp.synchronize()

            with wp.ScopedCapture(stream=self.stream) as step_cap:
                for _ in range(SUBSTEPS):
                    mjw.step(self.wp_model, self.wp_data)
                mjw.kinematics(self.wp_model, self.wp_data)
                mjw.com_pos(self.wp_model, self.wp_data)
            self._step_graph = step_cap.graph

            with wp.ScopedCapture(stream=self.stream) as kin_cap:
                mjw.kinematics(self.wp_model, self.wp_data)
                mjw.com_pos(self.wp_model, self.wp_data)
            self._kin_graph = kin_cap.graph

    def _geometry(self) -> tuple[torch.Tensor, ...]:
        root = self.xpos[:, self.chassis_id, None, :]
        rot = self.xmat[:, self.chassis_id]
        hands_body = (self.xpos[:, self._hand_ids_t] - root) @ rot
        rots_body = rot.transpose(-1, -2)[:, None] @ self.xmat[:, self._hand_ids_t]
        axes_body = self.xaxis[:, self._joint_ids_t] @ rot
        anchors_body = (self.xanchor[:, self._joint_ids_t] - root) @ rot
        com_body_xy = ((self.subtree_com[:, self.chassis_id, None, :] - root) @ rot)[:, 0, :2]
        sub_com_body = (self.subtree_com[:, self._jnt_body_ids_t] - root) @ rot
        head_center_w = self.xpos[:, self.head_id] + (
            self.xmat[:, self.head_id] @ self.head_col_offset
        )
        head_top_z = head_center_w[:, 2] + HEAD_RADIUS
        return hands_body, rots_body, axes_body, anchors_body, com_body_xy, sub_com_body, head_top_z

    def reset_where(
        self,
        mask: torch.Tensor,
        scenario_indices: torch.Tensor,
        *,
        randomize: bool = False,
        servo_shift: bool = False,
    ) -> torch.Tensor:
        if not bool(mask.any()):
            return self.obs
        self.reset_mask.copy_(mask)
        with self._wp.ScopedStream(self.stream):
            self._mjw.reset_data(self.wp_model, self.wp_data, self.wp_reset_mask)

        q_init = self.home_q[None].expand(self.count, -1).clone()
        if randomize:
            q_init = (q_init + 0.03 * torch.randn_like(q_init)).clamp(
                self.bounds[:, 0] + 0.02, self.bounds[:, 1] - 0.02
            )
        mask2 = mask[:, None]
        self.qpos[:, self._joint_q] = torch.where(mask2, q_init, self.qpos[:, self._joint_q])
        self.ctrl[:, self._joint_act] = torch.where(mask2, q_init, self.ctrl[:, self._joint_act])
        self.ctrl[:, self._base_act] = torch.where(mask2, 0.0, self.ctrl[:, self._base_act])

        init_base = self.sc_init_base[scenario_indices]
        init_box = self.sc_init_box[scenario_indices]
        obs_xy = self.sc_obs_xy[scenario_indices]
        is_g_val = self.sc_is_gauntlet[scenario_indices]
        is_g = is_g_val > 0.5
        obs2_sc = self.sc_obs2_xy[scenario_indices]
        oh_sc = self.sc_overhead_pose[scenario_indices]
        self.qpos[:, self._base_q] = torch.where(mask2, init_base, self.qpos[:, self._base_q])
        self.qpos[:, self._box_q] = torch.where(mask2, init_box, self.qpos[:, self._box_q])
        self.mocap_pos[:, self.obs1_mocap, :2] = torch.where(
            mask2, obs_xy, self.mocap_pos[:, self.obs1_mocap, :2]
        )
        self.mocap_pos[:, self.obs1_mocap, 2] = torch.where(
            mask, 0.60, self.mocap_pos[:, self.obs1_mocap, 2]
        )
        obs2_tgt = torch.where(
            is_g[:, None], obs2_sc, obs_xy.new_tensor([-10.0, 0.0]).expand_as(obs2_sc)
        )
        self.mocap_pos[:, self.obs2_mocap, :2] = torch.where(
            mask2, obs2_tgt, self.mocap_pos[:, self.obs2_mocap, :2]
        )
        self.mocap_pos[:, self.obs2_mocap, 2] = torch.where(
            mask, 0.60, self.mocap_pos[:, self.obs2_mocap, 2]
        )
        oh_pos_g = torch.stack((oh_sc[:, 0], oh_sc[:, 1], oh_sc[:, 3] + OVERHEAD_HALF_Z), dim=-1)
        oh_pos_off = oh_sc.new_tensor([-10.0, 0.0, 3.20]).expand_as(oh_pos_g)
        oh_pos_tgt = torch.where(is_g[:, None], oh_pos_g, oh_pos_off)
        self.mocap_pos[:, self.oh_mocap] = torch.where(
            mask2, oh_pos_tgt, self.mocap_pos[:, self.oh_mocap]
        )
        zeros_1 = torch.zeros_like(oh_sc[:, 2])
        oh_quat_g = torch.stack(
            (torch.cos(0.5 * oh_sc[:, 2]), zeros_1, zeros_1, torch.sin(0.5 * oh_sc[:, 2])), dim=-1
        )
        oh_quat_off = oh_sc.new_tensor([1.0, 0.0, 0.0, 0.0]).expand_as(oh_quat_g)
        oh_quat_tgt = torch.where(is_g[:, None], oh_quat_g, oh_quat_off)
        self.mocap_quat[:, self.oh_mocap] = torch.where(
            mask2, oh_quat_tgt, self.mocap_quat[:, self.oh_mocap]
        )

        with self._wp.ScopedStream(self.stream):
            self._wp.capture_launch(self._kin_graph)

        self.is_push = torch.where(mask, self.sc_is_push[scenario_indices], self.is_push)
        self.is_gauntlet = torch.where(mask, is_g_val, self.is_gauntlet)
        self.goal_pose = torch.where(mask2, self.sc_goal_pose[scenario_indices], self.goal_pose)
        self.obs_xy = torch.where(mask2, obs_xy, self.obs_xy)
        self.obs2_xy = torch.where(mask2, obs2_sc, self.obs2_xy)
        self.overhead_pose = torch.where(mask2, oh_sc, self.overhead_pose)
        self.age = torch.where(mask, 0, self.age)
        self.ever_collided = torch.where(mask, False, self.ever_collided)
        self.prev_base_cmd = torch.where(mask2, 0.0, self.prev_base_cmd)
        self.prev_base_acc = torch.where(mask2, 0.0, self.prev_base_acc)
        self.prev_crouch = torch.where(mask, 0.0, self.prev_crouch)
        self.prev_crouch_vel = torch.where(mask, 0.0, self.prev_crouch_vel)
        self.prev_action = torch.where(mask2, 0.0, self.prev_action)
        self.prev2_action = torch.where(mask2, 0.0, self.prev2_action)

        gain = torch.ones((self.count, 1), dtype=torch.float32, device=self.device)
        delay = torch.zeros((self.count, 1), dtype=torch.bool, device=self.device)
        if randomize:
            gain = 0.85 + 0.30 * torch.rand_like(gain)
            delay = torch.rand_like(gain) < 0.16
        elif servo_shift:
            serial = torch.arange(self.count, device=self.device)[:, None]
            gain = 0.85 + 0.30 * (serial % 17) / 16.0
            delay = (serial % 2) == 0
        self.servo_gain = torch.where(mask2, gain, self.servo_gain)
        self.action_delay = torch.where(mask2, delay, self.action_delay)

        q = self.qpos[:, self._joint_q]
        qd = self.qvel[:, self._joint_v]
        base_pos = self.qpos[:, self._base_q]
        base_vel = self.qvel[:, self._base_v]
        box_pos = self.qpos[:, self._box_q]
        box_vel = self.qvel[:, self._box_v]
        hands, rots, axes, anchors, com_xy, sub_com, head_top_z = self._geometry()
        self.prev_q_cmd = torch.where(mask2, q, self.prev_q_cmd)
        self._kin = (q, hands, rots, axes, anchors, com_xy, sub_com)
        self.obs = self._assemble_obs(
            q, qd, base_pos, base_vel, box_pos, box_vel, hands, com_xy, head_top_z
        )
        self.prev_obs = torch.where(mask2, self.obs, self.prev_obs)
        init_d = self._init_dist(self.obs)
        self.prev_dist = torch.where(mask, init_d, self.prev_dist)
        return self.obs

    def reset(
        self,
        scenario_indices: torch.Tensor,
        *,
        randomize: bool = False,
        servo_shift: bool = False,
    ) -> torch.Tensor:
        return self.reset_where(
            torch.ones(self.count, dtype=torch.bool, device=self.device),
            scenario_indices,
            randomize=randomize,
            servo_shift=servo_shift,
        )

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        action = action.clamp(-1.0, 1.0)
        prev_obs = self.obs
        q, hands, rots, axes, anchors, com_xy, sub_com = self._kin
        q_target, base_twist, base_acc, crouch, crouch_vel = wbc_decode(
            q, self.prev_q_cmd, self.prev_base_cmd, action, hands, rots, axes, anchors,
            com_xy, sub_com, self.home_hands, self.home_rots, self.home_com_xy, self.chain,
            self.bounds, self.joint_rate, self.base_rate, self.base_accel, self.hand_offset,
            self.sub_mass_ratio, self.wbc_weights_ext, self.wbc_freedom_ext, self.wbc_reg_ext,
            home_q=self.home_q,
            prev_base_acc=self.prev_base_acc,
            prev_crouch=self.prev_crouch,
            prev_crouch_vel=self.prev_crouch_vel,
            base_jerk=self.base_jerk,
        )
        applied_q = torch.where(self.action_delay, self.prev_q_cmd, q_target)
        applied_q = (q + self.servo_gain * (applied_q - q)).clamp(
            self.bounds[:, 0], self.bounds[:, 1]
        )
        applied_base = torch.where(self.action_delay, self.prev_base_cmd, base_twist)

        yaw = self.qpos[:, self._base_q[2]]
        world_xy = rotate_xy_torch(applied_base[:, :2], yaw)
        self.ctrl[:, self._joint_act] = applied_q
        self.ctrl[:, self._base_act] = torch.cat((world_xy, applied_base[:, 2:3]), dim=-1)

        with self._wp.ScopedStream(self.stream):
            self._wp.capture_launch(self._step_graph)

        self.age += 1
        self.prev_q_cmd = q_target
        self.prev_base_cmd = base_twist
        self.prev_base_acc = base_acc
        self.prev_crouch = crouch
        self.prev_crouch_vel = crouch_vel
        q = self.qpos[:, self._joint_q]
        qd = self.qvel[:, self._joint_v]
        base_pos = self.qpos[:, self._base_q]
        base_vel = self.qvel[:, self._base_v]
        box_pos = self.qpos[:, self._box_q]
        box_vel = self.qvel[:, self._box_v]
        hands, rots, axes, anchors, com_xy, sub_com, head_top_z = self._geometry()
        self._kin = (q, hands, rots, axes, anchors, com_xy, sub_com)
        self.obs = self._assemble_obs(
            q, qd, base_pos, base_vel, box_pos, box_vel, hands, com_xy, head_top_z
        )

        f_j = self.actuator_force[:, self._joint_act]
        f_b = self.actuator_force[:, self._base_act]
        head_drop = (STANDING_TOP_Z - head_top_z).clamp(min=0.0) * 4.0
        power_watts = (
            torch.relu(f_j * qd).sum(dim=-1)
            + torch.relu(f_b * base_vel).sum(dim=-1)
            + 0.08 * f_j.square().sum(dim=-1)
            + 0.006 * f_b.square().sum(dim=-1)
            + 6.5 * head_drop.square()
        )
        metrics = compute_reward_and_metrics(
            self.prev_dist, self.obs, action, self.prev_action, self.home_hands,
            prev_obs=prev_obs, prev2_action=self.prev2_action,
            base_rate=self.base_rate, power_watts=power_watts,
        )
        self.prev_obs = prev_obs
        self.prev_dist = metrics["task_dist"]
        self.prev2_action = self.prev_action
        self.prev_action = action
        self.ever_collided |= metrics["collided"]
        done = self.age >= EPISODE
        success = torch.where(
            self.is_push > 0.5,
            metrics["d_box"] <= 0.12,
            (metrics["d_nav"] <= 0.12) & (metrics["dyaw_nav"] <= 0.22),
        ) & (~self.ever_collided)
        info: dict[str, Any] = {
            **metrics,
            "ever_collided": self.ever_collided.clone(),
            "success": success,
            "is_push": self.is_push.clone(),
        }
        return self.obs, metrics["reward"], done, info
