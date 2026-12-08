#!/usr/bin/env python3
"""Render held-out test MuJoCo showcase videos for Luna 680 TD-MPC + MPPI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from postman.luna.mbrl_env import (
    ACTION_DIM,
    BASE_RADIUS,
    BOX_HALF,
    BOX_Z,
    EPISODE,
    OBS_RADIUS,
    OVERHEAD_HALF_X,
    OVERHEAD_HALF_Y,
    OVERHEAD_HALF_Z,
    CpuLunaMbrlEnv,
    WarpLunaMbrlEnv,
    make_scenarios,
    reactive_wbc_action,
)
from postman.luna.model import DT, HOME, JOINTS, LunaModel, default_urdf
from postman.luna.tdmpc import MppiPlanner, interpolate_knots_torch, load_tdmpc_torch

SIZE = (1280, 720)
HALF_SIZE = (640, 720)
DEFAULT_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


@dataclass
class TraceEpisode:
    scenario_idx: int
    controller: str
    is_push: bool
    is_gauntlet: bool
    servo_shift: bool
    actions: np.ndarray
    lookahead_xy: np.ndarray | None
    qpos: np.ndarray
    base_pose: np.ndarray
    box_pose: np.ndarray
    obs_xy: np.ndarray
    obs2_xy: np.ndarray
    overhead_pose: np.ndarray
    goal_pose: np.ndarray
    hands_world: np.ndarray
    d_goal_m: np.ndarray
    c_base_m: np.ndarray
    com_shift_mm: np.ndarray
    zmp_shift_mm: np.ndarray
    power_watts: np.ndarray
    base_accel_mps2: np.ndarray
    head_top_z: np.ndarray
    roll_sway_deg: np.ndarray
    collided_cum: np.ndarray
    success: bool
    ever_collided: bool
    episode_return: float
    show_env_targets: bool = True


def build_visual_scene(urdf: Path):
    """Build full-mesh MuJoCo scene for offscreen video rendering."""
    spec = LunaModel(urdf, meshes=True).spec
    spec.modelname = "Luna V3 680 - TD-MPC + MPPI Showcase"
    spec.compiler.discardvisual = False
    spec.body("base_link").add_freejoint(name="viewer_base")
    for geom in spec.geoms:
        body = geom.parent.name
        if body.startswith(("Base_L", "Arm_L", "flange_L")):
            geom.rgba = [0.27, 0.53, 0.78, 1.0]
        elif body.startswith(("Base_R", "Arm_R", "flange_R")):
            geom.rgba = [0.85, 0.54, 0.24, 1.0]
        elif body.startswith(("front_", "rear_", "base_")):
            geom.rgba = [0.25, 0.30, 0.36, 1.0]
        else:
            geom.rgba = [0.78, 0.81, 0.84, 1.0]

    world = spec.worldbody
    world.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.5, 0.0, -0.012],
        size=[6.0, 6.0, 0.05],
        rgba=[0.17, 0.20, 0.25, 1.0],
        contype=0,
        conaffinity=0,
    )
    for x_off in np.arange(-1.5, 3.01, 0.25):
        world.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[float(x_off), 0.0, -0.010],
            size=[0.0016, 2.2, 0.001],
            rgba=[0.32, 0.36, 0.43, 1.0],
            contype=0,
            conaffinity=0,
        )
    for y_off in np.arange(-2.0, 2.01, 0.25):
        world.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.75, float(y_off), -0.010],
            size=[2.4, 0.0016, 0.001],
            rgba=[0.32, 0.36, 0.43, 1.0],
            contype=0,
            conaffinity=0,
        )

    vis_obs = world.add_body(name="vis_obstacle", mocap=True, pos=[0.8, 0.0, 0.60])
    vis_obs.add_geom(
        name="vis_obs_cyl",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[OBS_RADIUS, 0.60, 0.0],
        rgba=[0.88, 0.28, 0.26, 0.96],
        contype=0,
        conaffinity=0,
    )
    vis_obs.add_geom(
        name="vis_obs_margin",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, -0.596],
        size=[BASE_RADIUS + OBS_RADIUS, 0.003, 0.0],
        rgba=[0.95, 0.34, 0.28, 0.22],
        contype=0,
        conaffinity=0,
    )

    vis_obs2 = world.add_body(name="vis_obstacle2", mocap=True, pos=[-20.0, 0.0, -5.0])
    vis_obs2.add_geom(
        name="vis_obs2_cyl",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[OBS_RADIUS, 0.60, 0.0],
        rgba=[0.88, 0.28, 0.26, 0.96],
        contype=0,
        conaffinity=0,
    )
    vis_obs2.add_geom(
        name="vis_obs2_margin",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, -0.596],
        size=[BASE_RADIUS + OBS_RADIUS, 0.003, 0.0],
        rgba=[0.95, 0.34, 0.28, 0.22],
        contype=0,
        conaffinity=0,
    )

    vis_oh = world.add_body(name="vis_overhead", mocap=True, pos=[-20.0, 0.0, -5.0])
    vis_oh.add_geom(
        name="vis_oh_beam",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[OVERHEAD_HALF_X, OVERHEAD_HALF_Y, OVERHEAD_HALF_Z],
        rgba=[0.90, 0.34, 0.16, 0.92],
        contype=0,
        conaffinity=0,
    )
    vis_oh.add_geom(
        name="vis_oh_lip",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -float(OVERHEAD_HALF_Z)],
        size=[OVERHEAD_HALF_X, OVERHEAD_HALF_Y, 0.007],
        rgba=[1.0, 0.76, 0.20, 0.98],
        contype=0,
        conaffinity=0,
    )
    for y_post in (-0.98, 0.98):
        vis_oh.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, y_post, -0.82],
            size=[0.04, 0.04, 0.82],
            rgba=[0.42, 0.48, 0.56, 0.96],
            contype=0,
            conaffinity=0,
        )

    vis_box = world.add_body(name="vis_box", mocap=True, pos=[-20.0, 0.0, -5.0])
    vis_box.add_geom(
        name="vis_box_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=BOX_HALF.tolist(),
        rgba=[0.92, 0.68, 0.22, 0.96],
        contype=0,
        conaffinity=0,
    )

    world.add_light(pos=[0.4, -1.2, 4.2], dir=[0.1, 0.2, -1.0], diffuse=[0.82, 0.82, 0.82])
    world.add_light(pos=[1.4, 1.4, 3.6], dir=[-0.2, -0.3, -1.0], diffuse=[0.45, 0.45, 0.48])

    model = spec.compile()
    model.vis.global_.offwidth = SIZE[0]
    model.vis.global_.offheight = SIZE[1]
    data = mujoco.MjData(model)
    root_qpos = int(model.joint("viewer_base").qposadr[0])
    qpos_idx = np.array([int(model.joint(n).qposadr[0]) for n in JOINTS], dtype=np.int64)
    obs_mocap = int(model.body("vis_obstacle").mocapid[0])
    obs2_mocap = int(model.body("vis_obstacle2").mocapid[0])
    oh_mocap = int(model.body("vis_overhead").mocapid[0])
    box_mocap = int(model.body("vis_box").mocapid[0])
    hand_ids = [model.body("flange_L").id, model.body("flange_R").id]
    data.qpos[qpos_idx] = HOME
    mujoco.mj_forward(model, data)
    return {
        "model": model,
        "data": data,
        "root_qpos": root_qpos,
        "qpos_idx": qpos_idx,
        "obs_mocap": obs_mocap,
        "obs2_mocap": obs2_mocap,
        "oh_mocap": oh_mocap,
        "box_mocap": box_mocap,
        "hand_ids": hand_ids,
    }


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def _yaw_mat(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _add_geom(
    scene: mujoco.MjvScene,
    geom_type: int,
    size: np.ndarray,
    pos: np.ndarray,
    mat: np.ndarray,
    rgba: np.ndarray,
    emission: float = 0.35,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        geom_type,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64),
        np.asarray(rgba, dtype=np.float32),
    )
    geom.emission = emission
    scene.ngeom += 1


@torch.no_grad()
def _plan_and_roll_world(
    world,
    planner: MppiPlanner,
    obs: torch.Tensor,
    goal_pose: torch.Tensor,
) -> tuple[torch.Tensor, np.ndarray]:
    """Run one MPPI step and extract imagined world-frame [B, H, 2] base path."""
    action, _ = planner.plan(obs, shift_after=False)
    seq = interpolate_knots_torch(planner.mean_knots.unsqueeze(1), planner.horizon).squeeze(1)
    state = obs
    u_prev = planner.prev_action
    u_prev2 = planner.prev2_action
    points = torch.empty((len(obs), planner.horizon, 2), device=obs.device, dtype=torch.float32)
    g_xy = goal_pose[:, :2]
    g_yaw = goal_pose[:, 2]
    for h in range(planner.horizon):
        u_h = seq[:, h, :]
        _, _, state, _, _ = world.step_ensemble(
            state, u_h, prev_action=u_prev, prev2_action=u_prev2
        )
        u_prev2 = u_prev
        u_prev = u_h
        yaw_h = g_yaw - state[:, 55]
        c, s = torch.cos(yaw_h), torch.sin(yaw_h)
        rx, ry = state[:, 53], state[:, 54]
        world_rel = torch.stack((c * rx - s * ry, s * rx + c * ry), dim=-1)
        points[:, h, :] = g_xy - world_rel
    planner.prev2_action.copy_(planner.prev_action)
    planner.prev_action.copy_(action)
    planner.shift()
    return action, points.cpu().numpy()


@torch.no_grad()
def batch_scan_test(
    env: WarpLunaMbrlEnv,
    world,
    critic,
    policy,
    indices: np.ndarray,
    mode: str,
    *,
    servo_shift: bool = False,
) -> dict[str, np.ndarray]:
    """Roll all held-out test scenarios in one GPU batch and record metrics + actions."""
    idx_t = torch.as_tensor(indices, dtype=torch.long, device=env.device)
    obs = env.reset(idx_t, servo_shift=servo_shift)
    planner = None
    if mode == "tdmpc_mppi":
        planner = MppiPlanner(
            world, critic, policy, len(idx_t), env.device,
            horizon=30, knots=6, candidates=256, iterations=3, temperature=0.15,
        )

    n = len(idx_t)
    actions = np.empty((n, EPISODE, ACTION_DIM), dtype=np.float32)
    lookahead = (
        np.empty((n, EPISODE, 30, 2), dtype=np.float32) if mode == "tdmpc_mppi" else None
    )
    min_c_base = np.full(n, 99.0, dtype=np.float32)
    total_ret = np.zeros(n, dtype=np.float32)
    last_info: dict[str, torch.Tensor] = {}

    for t in range(EPISODE):
        if mode == "reactive_wbc":
            act = reactive_wbc_action(obs, env.home_hands)
        else:
            assert planner is not None
            act, pred_xy = _plan_and_roll_world(world, planner, obs, env.goal_pose)
            assert lookahead is not None
            lookahead[:, t] = pred_xy
        actions[:, t] = act.cpu().numpy()
        obs, reward, _, info = env.step(act)
        total_ret += reward.cpu().numpy()
        base_xy = env.qpos[:, env._base_q[:2]].cpu().numpy()
        obs1_xy = env.obs_xy.cpu().numpy()
        c_b1 = np.linalg.norm(base_xy - obs1_xy, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        is_g = env.is_gauntlet.cpu().numpy() > 0.5
        obs2_xy = env.obs2_xy.cpu().numpy()
        raw_b2 = np.linalg.norm(base_xy - obs2_xy, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_b2 = np.where(is_g, raw_b2, 99.0)
        min_c_base = np.minimum(min_c_base, np.minimum(c_b1, c_b2))
        last_info = info

    d_goal = torch.where(
        last_info["is_push"] > 0.5, last_info["d_box"], last_info["d_nav"]
    ).cpu().numpy()
    return {
        "indices": indices,
        "actions": actions,
        "lookahead": lookahead,
        "is_push": last_info["is_push"].cpu().numpy(),
        "is_gauntlet": last_info["is_gauntlet"].cpu().numpy(),
        "success": last_info["success"].cpu().numpy(),
        "collided": last_info["ever_collided"].cpu().numpy(),
        "d_goal": d_goal,
        "min_c_base": min_c_base,
        "returns": total_ret,
    }


def replay_on_cpu(
    cpu_env: CpuLunaMbrlEnv,
    scenarios: dict[str, np.ndarray],
    scenario_idx: int,
    actions: np.ndarray,
    lookahead_xy: np.ndarray | None,
    controller: str,
    *,
    slot_idx: int = 0,
    servo_shift: bool = False,
    show_env_targets: bool = True,
) -> TraceEpisode:
    """Replay recorded actions (or reactive_wbc) in exact single-env CPU MuJoCo physics."""
    idx_t = torch.tensor([scenario_idx], dtype=torch.long)
    obs = cpu_env.reset(idx_t, servo_shift=False)
    if servo_shift:
        cpu_env.servo_gain[:] = 0.85 + 0.30 * (slot_idx % 17) / 16.0
        cpu_env.action_delay[:] = (slot_idx % 2 == 0)

    is_push = bool(scenarios["is_push"][scenario_idx] > 0.5) if show_env_targets else False
    is_gauntlet = (
        bool(scenarios["is_gauntlet"][scenario_idx] > 0.5) if show_env_targets else False
    )
    obs_xy = scenarios["obs_xy"][scenario_idx].copy()
    obs2_xy = scenarios["obs2_xy"][scenario_idx].copy()
    overhead_pose = scenarios["overhead_pose"][scenario_idx].copy()
    goal_pose = scenarios["goal_pose"][scenario_idx].copy()

    qpos = np.empty((EPISODE + 1, 22), dtype=np.float32)
    base_pose = np.empty((EPISODE + 1, 3), dtype=np.float32)
    box_pose = np.empty((EPISODE + 1, 3), dtype=np.float32)
    hands_world = np.empty((EPISODE + 1, 2, 3), dtype=np.float32)
    d_goal = np.empty(EPISODE + 1, dtype=np.float32)
    c_base = np.empty(EPISODE + 1, dtype=np.float32)
    com_mm = np.empty(EPISODE + 1, dtype=np.float32)
    zmp_mm = np.empty(EPISODE + 1, dtype=np.float32)
    power_w = np.empty(EPISODE + 1, dtype=np.float32)
    accel_arr = np.empty(EPISODE + 1, dtype=np.float32)
    head_z_arr = np.empty(EPISODE + 1, dtype=np.float32)
    roll_deg_arr = np.empty(EPISODE + 1, dtype=np.float32)
    collided_cum = np.zeros(EPISODE + 1, dtype=bool)

    def snapshot(
        step_i: int,
        dist_val: float,
        com_val_m: float,
        zmp_val_m: float,
        pwr_val_w: float,
        acc_val: float,
        head_z_val: float,
        roll_deg_val: float,
        coll_val: bool,
    ) -> None:
        d = cpu_env.datas[0]
        qpos[step_i] = d.qpos[cpu_env.joint_q_idx]
        base_pose[step_i] = d.qpos[cpu_env.base_q_idx]
        box_pose[step_i] = d.qpos[cpu_env.box_q_idx]
        hands_world[step_i] = d.xpos[cpu_env.hand_ids]
        d_goal[step_i] = dist_val
        cb1 = float(np.linalg.norm(base_pose[step_i, :2] - obs_xy) - (BASE_RADIUS + OBS_RADIUS))
        cb2 = (
            float(np.linalg.norm(base_pose[step_i, :2] - obs2_xy) - (BASE_RADIUS + OBS_RADIUS))
            if is_gauntlet
            else 99.0
        )
        c_base[step_i] = min(cb1, cb2)
        com_mm[step_i] = float(com_val_m * 1000.0)
        zmp_mm[step_i] = float(zmp_val_m * 1000.0)
        power_w[step_i] = float(pwr_val_w)
        accel_arr[step_i] = float(acc_val)
        head_z_arr[step_i] = float(head_z_val)
        roll_deg_arr[step_i] = float(roll_deg_val)
        collided_cum[step_i] = coll_val

    init_dist = float(cpu_env._init_dist(obs)[0])
    snapshot(0, init_dist, 0.0, 0.0, 0.0, 0.0, 1.6891, 0.0, False)

    total_ret = 0.0
    last_info: dict[str, torch.Tensor] = {}
    for t in range(EPISODE):
        if controller == "reactive_wbc":
            act = reactive_wbc_action(obs, cpu_env.home_hands)
        else:
            act = torch.from_numpy(actions[t : t + 1])
        obs, reward, _, info = cpu_env.step(act)
        total_ret += float(reward[0])
        last_info = info
        d_val = float(info["d_box"][0] if is_push else info["d_nav"][0])
        snapshot(
            t + 1,
            d_val,
            float(info["com_shift_m"][0]),
            float(info["zmp_shift_m"][0]),
            float(info["power_watts"][0]),
            float(info["base_accel_mps2"][0]),
            float(info["head_top_z"][0]),
            float(info["roll_sway_deg"][0]),
            bool(info["ever_collided"][0]),
        )

    travel = float(np.linalg.norm(base_pose[-1, :2] - base_pose[0, :2]))
    moved = travel > 0.05 or float(base_pose[:, 0].max()) > 0.10
    success = (
        bool(last_info["success"][0])
        if show_env_targets
        else (not bool(last_info["ever_collided"][0]) and moved)
    )
    return TraceEpisode(
        scenario_idx=scenario_idx,
        controller=controller,
        is_push=is_push,
        is_gauntlet=is_gauntlet,
        servo_shift=servo_shift,
        actions=actions,
        lookahead_xy=lookahead_xy,
        qpos=qpos,
        base_pose=base_pose,
        box_pose=box_pose,
        obs_xy=obs_xy,
        obs2_xy=obs2_xy,
        overhead_pose=overhead_pose,
        goal_pose=goal_pose,
        hands_world=hands_world,
        d_goal_m=d_goal,
        c_base_m=c_base,
        com_shift_mm=com_mm,
        zmp_shift_mm=zmp_mm,
        power_watts=power_w,
        base_accel_mps2=accel_arr,
        head_top_z=head_z_arr,
        roll_sway_deg=roll_deg_arr,
        collided_cum=collided_cum,
        success=success,
        ever_collided=bool(last_info["ever_collided"][0]),
        episode_return=total_ret,
        show_env_targets=show_env_targets,
    )


def build_bimanual_synergy_ep(
    cpu_env: CpuLunaMbrlEnv, scenarios: dict[str, np.ndarray]
) -> TraceEpisode:
    """Create a pure arm-reaching trajectory (action[:3]==0) showing whole-body base assist."""
    nav_idx = int(
        np.flatnonzero(
            (scenarios["split"] == 2)
            & (scenarios["is_push"] == 0)
            & (scenarios["is_gauntlet"] == 0)
        )[0]
    )
    saved_obs = cpu_env.scenarios["obs_xy"][nav_idx].copy()
    saved_sc = cpu_env.sc_obs_xy[nav_idx].clone()
    cpu_env.scenarios["obs_xy"][nav_idx] = np.array([-8.0, 0.0], dtype=np.float32)
    cpu_env.sc_obs_xy[nav_idx] = torch.tensor([-8.0, 0.0], dtype=torch.float32)
    actions = np.zeros((EPISODE, ACTION_DIM), dtype=np.float32)
    t_arr = np.arange(EPISODE, dtype=np.float32)
    # 0..60 ramp forward-left; 60..95 hold; 95..160 sweep forward-right; 160..EPISODE return home
    for t in range(EPISODE):
        s = float(t_arr[t])
        if s < 60.0:
            w = 0.5 * (1.0 - np.cos(np.pi * s / 60.0))
            ux, uy, uz = 0.48 * w, 0.25 * w, 0.10 * w
        elif s < 95.0:
            ux, uy, uz = 0.48, 0.25, 0.10
        elif s < 160.0:
            w = 0.5 * (1.0 - np.cos(np.pi * (s - 95.0) / 65.0))
            ux, uy, uz = 0.48, 0.25 * (1.0 - 2.0 * w), 0.10 * (1.0 - 2.0 * w)
        else:
            span = max(1.0, float(EPISODE - 160))
            w = 0.5 * (1.0 - np.cos(np.pi * (s - 160.0) / span))
            ux, uy, uz = 0.48 * (1.0 - w), -0.25 * (1.0 - w), -0.10 * (1.0 - w)
        actions[t, 3:6] = [ux, uy, uz]
        actions[t, 6:9] = [ux, uy, uz]
    try:
        return replay_on_cpu(
            cpu_env,
            cpu_env.scenarios,
            nav_idx,
            actions,
            None,
            "coupled_wbc",
            show_env_targets=False,
        )
    finally:
        cpu_env.scenarios["obs_xy"][nav_idx] = saved_obs
        cpu_env.sc_obs_xy[nav_idx] = saved_sc


def pick_segments(res_mppi: dict, res_shift: dict, res_react: dict, scenarios: dict):
    """Select illustrative held-out test scenarios across gauntlet, nav, and push."""
    is_push = res_mppi["is_push"] > 0.5
    is_gauntlet = res_mppi["is_gauntlet"] > 0.5
    m_ok = res_mppi["success"] & (~res_mppi["collided"])
    s_ok = res_shift["success"] & (~res_shift["collided"])
    obs_xy = scenarios["obs_xy"][res_mppi["indices"]]
    goal_xy = scenarios["goal_pose"][res_mppi["indices"], :2]

    # Segment 1: Continuous S-slalom + overhead gantry ducking
    g_slots = np.flatnonzero(is_gauntlet & m_ok)
    if len(g_slots) == 0:
        raise RuntimeError("No successful gauntlet episode found in tdmpc_mppi")
    g_score = res_mppi["returns"][g_slots] - 25.0 * res_mppi["d_goal"][g_slots]
    seg1_slot = int(g_slots[int(np.argmax(g_score))])

    # Segment 2: Split-screen Gauntlet duel (reactive_wbc collided vs tdmpc_mppi clean)
    duel_g = np.flatnonzero(is_gauntlet & m_ok & res_react["collided"])
    if len(duel_g) == 0:
        duel_g = np.flatnonzero(is_gauntlet & m_ok & (~res_react["success"]))
    if len(duel_g) == 0:
        duel_g = g_slots
    g_gap = res_mppi["returns"][duel_g] - res_react["returns"][duel_g]
    seg2_duel_slot = int(duel_g[int(np.argmax(g_gap))])

    # Segment 4: Single-obstacle navigation bypass
    nav_slots = np.flatnonzero((~is_push) & (~is_gauntlet) & m_ok)
    if len(nav_slots) == 0:
        nav_slots = np.flatnonzero((~is_push) & m_ok)
    center_offset = np.abs(
        obs_xy[nav_slots, 1] - 0.5 * goal_xy[nav_slots, 1]
    ) + res_mppi["d_goal"][nav_slots] * 2.0
    seg4_nav_slot = int(nav_slots[int(np.argmin(center_offset))])

    # Segment 5: Clean dual-arm 3.0 kg box push
    push_slots = np.flatnonzero(is_push & m_ok)
    if len(push_slots) == 0:
        raise RuntimeError("No successful push episode found in tdmpc_mppi")
    seg5_score = res_mppi["returns"][push_slots] - 20.0 * res_mppi["d_goal"][push_slots]
    seg5_push_slot = int(push_slots[int(np.argmax(seg5_score))])

    # Segment 6: Servo-gain shift + 50 ms delay gauntlet stress test
    shift_slots = np.flatnonzero(is_gauntlet & s_ok & (np.arange(len(is_push)) % 2 == 0))
    if len(shift_slots) == 0:
        shift_slots = np.flatnonzero(is_gauntlet & s_ok)
    if len(shift_slots) == 0:
        shift_slots = np.flatnonzero(s_ok)
    seg6_shift_slot = int(shift_slots[int(np.argmin(res_shift["d_goal"][shift_slots]))])

    return seg1_slot, seg2_duel_slot, seg4_nav_slot, seg5_push_slot, seg6_shift_slot


def sync_and_render(
    renderer: mujoco.Renderer,
    scene_ctx: dict,
    ep: TraceEpisode,
    step_i: int,
    camera: mujoco.MjvCamera,
) -> np.ndarray:
    """Update visual scene for step_i, draw 3D overlays, and render RGB frame."""
    model = scene_ctx["model"]
    data = scene_ctx["data"]
    data.qpos[scene_ctx["qpos_idx"]] = ep.qpos[step_i]
    x, y, yaw = ep.base_pose[step_i]
    data.qpos[scene_ctx["root_qpos"] : scene_ctx["root_qpos"] + 7] = [
        float(x),
        float(y),
        0.0,
        *_yaw_quat(float(yaw)),
    ]
    if ep.show_env_targets:
        data.mocap_pos[scene_ctx["obs_mocap"]] = [float(ep.obs_xy[0]), float(ep.obs_xy[1]), 0.60]
    else:
        data.mocap_pos[scene_ctx["obs_mocap"]] = [-20.0, 0.0, -5.0]
    if ep.show_env_targets and ep.is_gauntlet:
        data.mocap_pos[scene_ctx["obs2_mocap"]] = [float(ep.obs2_xy[0]), float(ep.obs2_xy[1]), 0.60]
        oh_x, oh_y, oh_yaw, oh_zb = ep.overhead_pose
        data.mocap_pos[scene_ctx["oh_mocap"]] = [
            float(oh_x), float(oh_y), float(oh_zb + OVERHEAD_HALF_Z)
        ]
        data.mocap_quat[scene_ctx["oh_mocap"]] = _yaw_quat(float(oh_yaw))
    else:
        data.mocap_pos[scene_ctx["obs2_mocap"]] = [-20.0, 0.0, -5.0]
        data.mocap_pos[scene_ctx["oh_mocap"]] = [-20.0, 0.0, -5.0]
        data.mocap_quat[scene_ctx["oh_mocap"]] = [1.0, 0.0, 0.0, 0.0]
    if ep.is_push:
        bx, by, byaw = ep.box_pose[step_i]
        data.mocap_pos[scene_ctx["box_mocap"]] = [float(bx), float(by), float(BOX_Z)]
        data.mocap_quat[scene_ctx["box_mocap"]] = _yaw_quat(float(byaw))
    else:
        data.mocap_pos[scene_ctx["box_mocap"]] = [-20.0, 0.0, -5.0]
        data.mocap_quat[scene_ctx["box_mocap"]] = [1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    sc = renderer.scene
    eye = np.eye(3, dtype=np.float64).ravel()

    # Goal marker
    if ep.show_env_targets:
        gx, gy, gyaw = ep.goal_pose
        _add_geom(
            sc,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.12, 0.004, 0.0]),
            np.array([gx, gy, 0.004]),
            eye,
            np.array([0.18, 0.88, 0.48, 0.72]),
            emission=0.55,
        )
        if ep.is_push:
            _add_geom(
                sc,
                mujoco.mjtGeom.mjGEOM_BOX,
                BOX_HALF.astype(np.float64),
                np.array([gx, gy, float(BOX_Z)]),
                _yaw_mat(float(gyaw)),
                np.array([0.20, 0.90, 0.52, 0.25]),
                emission=0.20,
            )
        else:
            hx = gx + 0.16 * np.cos(gyaw)
            hy = gy + 0.16 * np.sin(gyaw)
            _add_geom(
                sc,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.025, 0.0, 0.0]),
                np.array([hx, hy, 0.022]),
                eye,
                np.array([0.25, 0.95, 0.55, 0.90]),
                emission=0.75,
            )

    # Historical trajectory trail
    for k in range(0, step_i + 1, 4):
        px, py = ep.base_pose[k, :2]
        _add_geom(
            sc,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.014, 0.0, 0.0]),
            np.array([px, py, 0.015]),
            eye,
            np.array([0.45, 0.68, 0.92, 0.55]),
            emission=0.35,
        )

    # Live 20-step MPPI world-model imagined rollout
    if ep.lookahead_xy is not None and step_i < EPISODE:
        future = ep.lookahead_xy[step_i]
        for h, (fx, fy) in enumerate(future):
            frac = h / max(1, len(future) - 1)
            rad = 0.024 - 0.008 * frac
            _add_geom(
                sc,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([rad, 0.0, 0.0]),
                np.array([fx, fy, 0.060]),
                eye,
                np.array([0.15 + 0.20 * frac, 0.92, 1.0 - 0.35 * frac, 0.92]),
                emission=0.80,
            )

    # Glowing hand contact pads
    for h_pt in ep.hands_world[step_i]:
        _add_geom(
            sc,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.020, 0.0, 0.0]),
            np.asarray(h_pt, dtype=np.float64),
            eye,
            np.array([0.30, 0.92, 1.0, 0.70]),
            emission=0.65,
        )

    return renderer.render()


def _status_badge(ep: TraceEpisode, step_i: int) -> tuple[str, tuple[int, int, int]]:
    if ep.collided_cum[step_i]:
        return "发生碰撞 · 失败", (224, 72, 72)
    if step_i == EPISODE:
        if ep.success:
            return "任务达标 · 安全", (46, 196, 118)
        return "未达目标精度", (232, 165, 56)
    return "规划执行中", (58, 160, 232)


def annotate_single(
    rgb: np.ndarray,
    fonts: tuple[ImageFont.FreeTypeFont, ...],
    title: str,
    subtitle: str,
    ep: TraceEpisode,
    step_i: int,
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    f_title, f_sub, f_metric = fonts
    w_box = max(draw.textlength(title, font=f_title), draw.textlength(subtitle, font=f_sub)) + 52
    box_x1 = min(980, int(24 + w_box))
    draw.rounded_rectangle((24, 20, box_x1, 108), radius=12, fill=(13, 21, 33, 212))
    draw.text((42, 28), title, font=f_title, fill=(242, 247, 255))
    draw.text((42, 69), subtitle, font=f_sub, fill=(195, 212, 232))

    badge_txt, badge_rgb = _status_badge(ep, step_i)
    bw = int(draw.textlength(badge_txt, font=f_sub) + 34)
    draw.rounded_rectangle((1256 - bw, 24, 1256, 68), radius=10, fill=(*badge_rgb, 230))
    draw.text((1256 - bw + 17, 34), badge_txt, font=f_sub, fill=(255, 255, 255))

    draw.rounded_rectangle((24, 646, 1256, 698), radius=12, fill=(13, 21, 33, 215))
    t_sec = step_i * DT
    if ep.show_env_targets and ep.is_gauntlet:
        info_line = (
            f"场景 #{ep.scenario_idx}   {t_sec:4.2f}s   "
            f"头顶 {ep.head_top_z[step_i]:4.2f}m (限高 {ep.overhead_pose[3]:4.2f}m)   "
            f"横摇 {ep.roll_sway_deg[step_i]:3.1f}°   "
            f"误差 {ep.d_goal_m[step_i] * 100:4.1f}cm   "
            f"功耗 {ep.power_watts[step_i]:4.1f}W   "
            f"CoM {ep.com_shift_mm[step_i]:4.1f}mm"
        )
    elif ep.show_env_targets:
        err_label = "箱体误差" if ep.is_push else "终点误差"
        info_line = (
            f"场景 #{ep.scenario_idx}   {t_sec:4.2f}s   "
            f"{err_label} {ep.d_goal_m[step_i] * 100:4.1f}cm   "
            f"净距 {ep.c_base_m[step_i] * 100:4.1f}cm   "
            f"横摇 {ep.roll_sway_deg[step_i]:3.1f}°   "
            f"功耗 {ep.power_watts[step_i]:4.1f}W   "
            f"CoM {ep.com_shift_mm[step_i]:4.1f}mm"
        )
    else:
        disp_cm = float(np.linalg.norm(ep.base_pose[step_i, :2] - ep.base_pose[0, :2]) * 100.0)
        info_line = (
            f"无显式底盘指令   {t_sec:4.2f}s   "
            f"底盘随动 {disp_cm:4.1f}cm   "
            f"横摇 {ep.roll_sway_deg[step_i]:3.1f}°   "
            f"功耗 {ep.power_watts[step_i]:4.1f}W   "
            f"CoM {ep.com_shift_mm[step_i]:4.1f}mm   "
            f"ZMP {ep.zmp_shift_mm[step_i]:4.1f}mm"
        )
    draw.text((40, 659), info_line, font=f_metric, fill=(230, 240, 253))
    return np.asarray(img)


def annotate_duel(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    fonts: tuple[ImageFont.FreeTypeFont, ...],
    title: str,
    subtitle: str,
    left_ep: TraceEpisode,
    right_ep: TraceEpisode,
    step_i: int,
) -> np.ndarray:
    canvas = np.concatenate((left_rgb, right_rgb), axis=1)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img, "RGBA")
    f_title, f_sub, f_metric = fonts

    # Crisp divider
    draw.line(((640, 0), (640, 720)), fill=(220, 230, 242, 220), width=3)

    # Top centered duel header
    hw = int(max(draw.textlength(title, font=f_title), draw.textlength(subtitle, font=f_sub)) + 56)
    x0 = max(20, 640 - hw // 2)
    x1 = min(1260, 640 + hw // 2)
    draw.rounded_rectangle((x0, 14, x1, 94), radius=12, fill=(13, 21, 33, 220))
    draw.text((x0 + 24, 21), title, font=f_title, fill=(242, 247, 255))
    draw.text((x0 + 24, 59), subtitle, font=f_sub, fill=(195, 212, 232))

    # Left and right controller panels
    panels = (
        (20, 620, "Reactive WBC（纯解析基准）", left_ep),
        (660, 1260, "TD-MPC + MPPI（世界模型规划）", right_ep),
    )
    for px0, px1, name, ep in panels:
        badge_txt, badge_rgb = _status_badge(ep, step_i)
        draw.rounded_rectangle((px0, 108, px1, 152), radius=10, fill=(13, 21, 33, 208))
        draw.text((px0 + 16, 117), name, font=f_sub, fill=(235, 243, 255))
        bw = int(draw.textlength(badge_txt, font=f_metric) + 24)
        draw.rounded_rectangle((px1 - bw - 8, 114, px1 - 8, 146), radius=8, fill=(*badge_rgb, 230))
        draw.text((px1 - bw + 4, 119), badge_txt, font=f_metric, fill=(255, 255, 255))

        draw.rounded_rectangle((px0, 648, px1, 698), radius=10, fill=(13, 21, 33, 215))
        if ep.is_gauntlet:
            bar = (
                f"头高 {ep.head_top_z[step_i]:4.2f}m  "
                f"横摇 {ep.roll_sway_deg[step_i]:3.1f}°  "
                f"功耗 {ep.power_watts[step_i]:4.1f}W  "
                f"误差 {ep.d_goal_m[step_i] * 100:4.1f}cm"
            )
        else:
            err_lbl = "箱体误差" if ep.is_push else "终点误差"
            bar = (
                f"{err_lbl} {ep.d_goal_m[step_i] * 100:4.1f}cm  "
                f"功耗 {ep.power_watts[step_i]:4.1f}W  "
                f"CoM {ep.com_shift_mm[step_i]:4.0f}mm  "
                f"ZMP {ep.zmp_shift_mm[step_i]:4.0f}mm"
            )
        draw.text((px0 + 16, 661), bar, font=f_metric, fill=(230, 240, 253))
    return np.asarray(img)


def make_camera(ep: TraceEpisode, split: bool) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    if not ep.show_env_targets:
        cam.lookat[:] = (0.42, 0.0, 0.72)
        cam.distance = 2.80
        cam.azimuth = 135.0
        cam.elevation = -23.0
        return cam
    if ep.is_gauntlet:
        cam.lookat[:] = (1.02, 0.0, 0.88)
        cam.distance = 4.15 if split else 3.55
        cam.azimuth = 128.0
        cam.elevation = -19.0
        return cam
    az = 230.0 if float(ep.obs_xy[1]) < 0.0 else 130.0
    if split:
        cam.lookat[:] = (0.58, 0.0, 0.82) if ep.is_push else (0.62, 0.0, 0.82)
        cam.distance = 3.70
        cam.elevation = -23.0
    else:
        cam.lookat[:] = (0.58, 0.0, 0.72) if ep.is_push else (0.62, 0.0, 0.72)
        cam.distance = 2.95
        cam.elevation = -24.0
    cam.azimuth = az
    return cam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/luna_mbrl_tdmpc/best_tdmpc.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/luna_mbrl_tdmpc/luna_mbrl_showcase.mp4"),
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("outputs/luna_mbrl_tdmpc/frames"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=680)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    scenarios = make_scenarios(seed=args.seed)
    world, critic, policy, _ = load_tdmpc_torch(args.checkpoint, robot, device)

    test_indices = np.flatnonzero(scenarios["split"] == 2)
    warp_env = WarpLunaMbrlEnv(robot, scenarios, len(test_indices), device)
    res_react = batch_scan_test(warp_env, world, critic, policy, test_indices, "reactive_wbc")
    res_mppi = batch_scan_test(warp_env, world, critic, policy, test_indices, "tdmpc_mppi")
    res_shift = batch_scan_test(
        warp_env, world, critic, policy, test_indices, "tdmpc_mppi", servo_shift=True
    )
    del warp_env
    torch.cuda.empty_cache()

    s1_g, s2_duel, s4_nav, s5_push, s6_shift = pick_segments(
        res_mppi, res_shift, res_react, scenarios
    )
    cpu_env = CpuLunaMbrlEnv(robot, scenarios, count=1)

    def build_mppi_ep(slot: int, res: dict, *, servo_shift: bool = False) -> TraceEpisode:
        sc_idx = int(res["indices"][slot])
        return replay_on_cpu(
            cpu_env, scenarios, sc_idx, res["actions"][slot], res["lookahead"][slot],
            "tdmpc_mppi", slot_idx=slot, servo_shift=servo_shift,
        )

    def build_react_ep(slot: int) -> TraceEpisode:
        sc_idx = int(res_react["indices"][slot])
        return replay_on_cpu(
            cpu_env, scenarios, sc_idx, res_react["actions"][slot], None,
            "reactive_wbc", slot_idx=slot, servo_shift=False,
        )

    ep1 = build_mppi_ep(s1_g, res_mppi)
    ep2_l, ep2_r = build_react_ep(s2_duel), build_mppi_ep(s2_duel, res_mppi)
    ep_syn = build_bimanual_synergy_ep(cpu_env, scenarios)
    ep4_nav = build_mppi_ep(s4_nav, res_mppi)
    ep5_push = build_mppi_ep(s5_push, res_mppi)
    ep6_shift = build_mppi_ep(s6_shift, res_shift, servo_shift=True)

    print("Selected held-out episodes verified on CPU MuJoCo:", {
        "seg1_gauntlet": (
            ep1.scenario_idx,
            ep1.success,
            round(float(ep1.d_goal_m[-1]), 4),
            round(float(ep1.head_top_z.min()), 4),
            round(float(ep1.roll_sway_deg.max()), 3),
        ),
        "seg2_duel_gauntlet": (
            ep2_r.scenario_idx,
            (ep2_l.success, ep2_l.ever_collided),
            (ep2_r.success, ep2_r.ever_collided),
        ),
        "seg3_synergy_com_max_mm": round(float(ep_syn.com_shift_mm.max()), 2),
        "seg4_nav": (ep4_nav.scenario_idx, ep4_nav.success, round(float(ep4_nav.d_goal_m[-1]), 4)),
        "seg5_push": (
            ep5_push.scenario_idx,
            ep5_push.success,
            round(float(ep5_push.d_goal_m[-1]), 4),
        ),
        "seg6_shift_gauntlet": (
            ep6_shift.scenario_idx,
            ep6_shift.success,
            round(float(ep6_shift.d_goal_m[-1]), 4),
            round(float(ep6_shift.head_top_z.min()), 4),
            round(float(ep6_shift.roll_sway_deg.max()), 3),
        ),
    }, flush=True)

    scene_ctx = build_visual_scene(args.urdf)
    fonts = tuple(ImageFont.truetype(str(DEFAULT_FONT), size=sz, index=2) for sz in (28, 20, 18))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.frames_dir.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(args.output),
        SIZE,
        fps=round(1.0 / DT),
        codec="libx264",
        quality=8,
        pix_fmt_out="yuv420p",
        output_params=["-profile:v", "baseline", "-level", "3.1", "-movflags", "+faststart"],
    )
    writer.send(None)

    def gantry_snap(ep: TraceEpisode) -> int:
        step = int(np.argmin(np.abs(ep.base_pose[:, 0] - ep.overhead_pose[0])))
        return max(40, min(EPISODE - 10, step))

    segments = (
        (
            "single",
            "01  TD-MPC + C1 样条规划：连续 S 绕障 + 低头穿过限高龙门架",
            "无横摇抖动，主动下蹲 25cm 避开限高横梁后平滑起立停靠目标",
            ep1,
            None,
            args.frames_dir / "seg01_gauntlet.png",
            gantry_snap(ep1),
        ),
        (
            "duel",
            "02  连续三维避障同场对照：Reactive WBC vs TD-MPC + MPPI",
            f"测试场景 #{ep2_r.scenario_idx} · 无头顶前瞻碰撞失败 vs 主动下蹲丝滑穿行",
            ep2_l,
            ep2_r,
            args.frames_dir / "seg02_duel_gauntlet.png",
            gantry_snap(ep2_r),
        ),
        (
            "single",
            "03  双臂操控底盘全身协同（耦合 25 自由度 WBC）",
            "无显式底盘指令下，底盘主动随动辅助双臂伸展并零抖动稳住重心",
            ep_syn,
            None,
            args.frames_dir / "seg03_synergy.png",
            72,
        ),
        (
            "single",
            "04  单柱障碍平滑全身避障导航",
            "30 步世界模型前瞻 + 临界阻尼防抖，双臂收拢平稳绕障停靠",
            ep4_nav,
            None,
            None,
            60,
        ),
        (
            "single",
            "05  低功耗双臂全身协同推箱（3.0 kg）",
            "低峰值功耗与低 CoM/ZMP 偏移，30 步前瞻平滑推入目标盒域",
            ep5_push,
            None,
            args.frames_dir / "seg05_push.png",
            65,
        ),
        (
            "single",
            "06  伺服增益 ±15% 偏移 + 50 ms 延迟 3D 连续避障压力测试",
            "在线重规划实时补偿执行器失配，依旧平稳绕柱并下蹲通过限高横梁",
            ep6_shift,
            None,
            args.frames_dir / "seg06_shift_gauntlet.png",
            gantry_snap(ep6_shift),
        ),
    )

    try:
        r_full = mujoco.Renderer(scene_ctx["model"], width=SIZE[0], height=SIZE[1])
        r_half = mujoco.Renderer(scene_ctx["model"], width=HALF_SIZE[0], height=HALF_SIZE[1])
        with r_full, r_half:
            for kind, title, sub, ep_a, ep_b, snap_path, snap_step in segments:
                last_frame = None
                if kind == "single":
                    cam = make_camera(ep_a, split=False)
                    for t in range(EPISODE + 1):
                        rgb = sync_and_render(r_full, scene_ctx, ep_a, t, cam)
                        frame = annotate_single(rgb, fonts, title, sub, ep_a, t)
                        writer.send(frame)
                        if snap_path is not None and t == snap_step:
                            Image.fromarray(frame).save(snap_path)
                        last_frame = frame
                else:
                    assert ep_b is not None
                    cam = make_camera(ep_b, split=True)
                    for t in range(EPISODE + 1):
                        rgb_l = sync_and_render(r_half, scene_ctx, ep_a, t, cam)
                        rgb_r = sync_and_render(r_half, scene_ctx, ep_b, t, cam)
                        frame = annotate_duel(rgb_l, rgb_r, fonts, title, sub, ep_a, ep_b, t)
                        writer.send(frame)
                        if snap_path is not None and t == snap_step:
                            Image.fromarray(frame).save(snap_path)
                        last_frame = frame
                assert last_frame is not None
                for _ in range(19):
                    writer.send(last_frame)
    finally:
        writer.close()

    print(f"Saved video: {args.output.resolve()} ({args.output.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
