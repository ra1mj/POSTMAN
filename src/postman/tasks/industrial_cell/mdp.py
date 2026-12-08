"""Wide-domain Tri-Anchor & 6-DoF contact MDP terms for Luna 680 Industrial Cell."""

from __future__ import annotations

import math
from typing import Any

import torch

from postman.asset_zoo.robots.luna_680 import BASE_RADIUS, HAND_RADIUS, HEAD_RADIUS

from .ego_bridge import (
    EGO_OBS_SLICE_INDICES,
    decode_ee_thorax_setpoints,
    decode_thorax_setpoint,
    sample_ego_commands,
)
from .industrial_scene import (
    BOLLARD_RADIUS,
    CORRIDOR_HALF_Y,
    GANTRY_HALF_X,
    GANTRY_HALF_Y,
    GANTRY_HALF_Z,
    TOTE_CENTER_Z,
    TOTE_POCKET_Y,
    WORKSTATION_TOP_Z,
)
from .kinematics_torch import quat_to_rotmat, rotmat_to_rpy, rpy_to_rotmat

SUCCESS_POS_ERR_M = 0.055
SUCCESS_YAW_ERR_RAD = 0.20

ACTOR_OBS_DIM = 138
CRITIC_OBS_DIM = 158
assert len(EGO_OBS_SLICE_INDICES) == 18


def _all_env_ids(env, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    return env_ids.to(device=env.device, dtype=torch.long)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    while c.ndim < xy.ndim - 1:
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def _yaw_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def _safe_norm(vec: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return (vec.square().sum(dim=dim) + 1e-12).sqrt()


def _anisotropic_err(goal: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    rel = goal @ actual.transpose(-1, -2)
    return 0.5 * torch.stack(
        (
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ),
        dim=-1,
    )


def ensure_industrial_state(env) -> dict[str, Any]:
    """Lazily allocate per-env wide-domain state, Tri-Anchor ego commands, and contact trackers."""
    state = getattr(env, "_industrial_state", None)
    if state is not None:
        return state
    n = env.num_envs
    dev = env.device
    default_mask = torch.zeros((n, 5), device=dev)
    default_mask[:, 4] = 1.0
    with torch.inference_mode(False):
        state = {
            "obs1_xy": torch.tensor([1.00, 0.22], device=dev).repeat(n, 1),
            "obs2_xy": torch.tensor([1.78, -0.22], device=dev).repeat(n, 1),
            "avoid1_y": torch.full((n,), -0.34, device=dev),
            "avoid2_y": torch.full((n,), 0.34, device=dev),
            "oh_pose": torch.tensor([2.40, 0.0, 0.0, 1.48], device=dev).repeat(n, 1),
            "tote_init": torch.tensor([3.46, 0.0, 0.0], device=dev).repeat(n, 1),
            "goal_pose": torch.tensor([3.76, 0.0, 0.0], device=dev).repeat(n, 1),
            "ego_cmd": torch.zeros((n, 14), device=dev),
            "ego_mask": default_mask,
            "prev_tote_err": torch.full((n,), 0.30, device=dev),
            "prev_tote_yaw_err": torch.zeros(n, device=dev),
            "prev_base_dist": torch.full((n,), 3.05, device=dev),
            "prev_pocket_d3": torch.full((n,), 0.45, device=dev),
            "just_reset_mask": torch.ones(n, device=dev, dtype=torch.bool),
            "ep_collided": torch.zeros(n, device=dev, dtype=torch.bool),
            "ep_min_gantry_clear": torch.full((n,), 1.0, device=dev),
            "ep_max_roll_deg": torch.zeros(n, device=dev),
            "ep_power_sum": torch.zeros(n, device=dev),
            "ep_force_sum": torch.zeros(n, device=dev),
            "ep_peak_force": torch.zeros(n, device=dev),
            "ep_max_tilt_deg": torch.zeros(n, device=dev),
            "ep_ego_th_sum": torch.zeros(n, device=dev),
            "ep_ego_ee_sum": torch.zeros(n, device=dev),
            "ep_ego_base_sum": torch.zeros(n, device=dev),
            "ep_min_self_clear": torch.full((n,), 1.0, device=dev),
            "ep_cbf_active_steps": torch.zeros(n, device=dev),
            "ep_act_rate_sq_sum": torch.zeros(n, device=dev),
            "ep_act_jerk_sq_sum": torch.zeros(n, device=dev),
            "ep_joint_acc_sq_sum": torch.zeros(n, device=dev),
            "ep_joint_jerk_sq_sum": torch.zeros(n, device=dev),
            "prev_act_1": torch.zeros((n, 14), device=dev),
            "prev_act_2": torch.zeros((n, 14), device=dev),
            "prev_qd_1": torch.zeros((n, 22), device=dev),
            "prev_qd_2": torch.zeros((n, 22), device=dev),
            "ep_steps": torch.zeros(n, device=dev, dtype=torch.long),
            "final_actor_obs": torch.zeros((n, ACTOR_OBS_DIM), device=dev),
            "final_critic_obs": torch.zeros((n, CRITIC_OBS_DIM), device=dev),
            "last_ep_success": torch.zeros(n, device=dev, dtype=torch.bool),
            "last_ep_docked": torch.zeros(n, device=dev, dtype=torch.bool),
            "last_ep_collided": torch.zeros(n, device=dev, dtype=torch.bool),
            "last_ep_pos_err": torch.zeros(n, device=dev),
            "last_ep_yaw_err": torch.zeros(n, device=dev),
            "last_ep_min_oh": torch.full((n,), 1.0, device=dev),
            "last_ep_max_roll": torch.zeros(n, device=dev),
            "last_ep_power": torch.zeros(n, device=dev),
            "last_ep_mean_force": torch.zeros(n, device=dev),
            "last_ep_peak_force": torch.zeros(n, device=dev),
            "last_ep_max_tilt": torch.zeros(n, device=dev),
            "last_ep_ego_th_err": torch.zeros(n, device=dev),
            "last_ep_ego_ee_err": torch.zeros(n, device=dev),
            "last_ep_ego_base_err": torch.zeros(n, device=dev),
            "last_advance_step": 0,
            "snapshot": {},
        }
    env._industrial_state = state
    return state


def sample_industrial_scenarios(
    count: int,
    *,
    device: str | torch.device = "cpu",
    stress_mode: bool = False,
    rng_seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Sample expanded wide-domain 3-stage scenarios (offset start, skewed gantry, rotated goal)."""
    gen = None
    if rng_seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(rng_seed)

    def _uni(lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.empty(shape, device=device).uniform_(lo, hi, generator=gen)

    init_x = _uni(-0.30, 0.20, (count,))
    init_y = _uni(-0.42, 0.42, (count,))
    init_yaw = _uni(-0.42, 0.42, (count,))

    obs1_x = torch.maximum(_uni(0.82, 1.06, (count,)), init_x + 0.85)
    obs1_y = _uni(-0.38, 0.38, (count,))

    obs2_x = torch.maximum(_uni(1.76, 1.98, (count,)), obs1_x + 0.90)
    stag_y = -torch.where(obs1_y >= 0.0, 1.0, -1.0) * _uni(0.10, 0.38, (count,))
    rand_y = _uni(-0.38, 0.38, (count,))
    use_stag = torch.rand(count, device=device, generator=gen) < 0.75
    obs2_y = torch.where(use_stag, stag_y, rand_y)

    oh_x = torch.maximum(_uni(2.48, 2.66, (count,)), obs2_x + 0.56)
    oh_y = _uni(-0.18, 0.18, (count,))
    oh_yaw = _uni(-0.16, 0.16, (count,))
    oh_z_lo, oh_z_hi = (1.42, 1.48) if stress_mode else (1.44, 1.62)
    oh_z_bottom = _uni(oh_z_lo, oh_z_hi, (count,))

    tote_x = _uni(3.42, 3.50, (count,))
    tote_y = _uni(-0.40, 0.40, (count,))
    tote_yaw = _uni(-0.40, 0.40, (count,))

    goal_x = (tote_x + _uni(0.20, 0.28, (count,))).clamp(3.62, 3.76)
    goal_y = (tote_y + _uni(-0.26, 0.26, (count,))).clamp(-0.46, 0.46)
    goal_yaw = _uni(-0.28, 0.28, (count,))

    return {
        "init_base": torch.stack((init_x, init_y, init_yaw), dim=-1),
        "obs1_xy": torch.stack((obs1_x, obs1_y), dim=-1),
        "obs2_xy": torch.stack((obs2_x, obs2_y), dim=-1),
        "oh_pose": torch.stack((oh_x, oh_y, oh_yaw, oh_z_bottom), dim=-1),
        "tote_init": torch.stack((tote_x, tote_y, tote_yaw), dim=-1),
        "goal_pose": torch.stack((goal_x, goal_y, goal_yaw), dim=-1),
    }


def reset_industrial_workcell(
    env,
    env_ids: torch.Tensor | None,
    *,
    stress_mode: bool = False,
    perturb_joints: bool = True,
    train_ws_mix: bool = False,
) -> None:
    """Capture pre-reset terminal obs/metrics, then reset 6-DoF tote, ego prompts, and robot."""
    ids = _all_env_ids(env, env_ids)
    n_reset = int(ids.numel())
    if n_reset == 0:
        return
    state = ensure_industrial_state(env)

    if int(getattr(env, "_sim_step_counter", 0)) > 0:
        snap = _compute_snapshot(env)
        a_obs = industrial_actor_obs(env)
        c_obs = industrial_critic_obs(env)
        state["final_actor_obs"][ids] = a_obs[ids]
        state["final_critic_obs"][ids] = c_obs[ids]
        state["last_ep_docked"][ids] = snap["docked"][ids]
        state["last_ep_collided"][ids] = state["ep_collided"][ids]
        state["last_ep_success"][ids] = snap["docked"][ids] & (~state["ep_collided"][ids])
        state["last_ep_pos_err"][ids] = snap["tote_pos_err"][ids]
        state["last_ep_yaw_err"][ids] = snap["tote_yaw_err"][ids]
        state["last_ep_min_oh"][ids] = state["ep_min_gantry_clear"][ids]
        state["last_ep_max_roll"][ids] = state["ep_max_roll_deg"][ids]
        steps = state["ep_steps"][ids].clamp(min=1).float()
        state["last_ep_power"][ids] = state["ep_power_sum"][ids] / steps
        state["last_ep_mean_force"][ids] = state["ep_force_sum"][ids] / steps
        state["last_ep_peak_force"][ids] = state["ep_peak_force"][ids]
        state["last_ep_max_tilt"][ids] = state["ep_max_tilt_deg"][ids]
        state["last_ep_ego_th_err"][ids] = state["ep_ego_th_sum"][ids] / steps
        state["last_ep_ego_ee_err"][ids] = state["ep_ego_ee_sum"][ids] / steps
        state["last_ep_ego_base_err"][ids] = state["ep_ego_base_sum"][ids] / steps

    override = getattr(env, "_scenario_override", None)
    if override is not None:
        scenarios = {
            key: val.to(device=env.device)[ids]
            if len(val) == env.num_envs
            else val.to(device=env.device)[:n_reset]
            for key, val in override.items()
        }
        perturb_q = False
    else:
        scenarios = sample_industrial_scenarios(n_reset, device=env.device, stress_mode=stress_mode)
        perturb_q = perturb_joints and not stress_mode

    ego_override = getattr(env, "_ego_override", None)
    if ego_override is not None:
        ov_cmd, ov_mask = ego_override
        ov_cmd_d = ov_cmd.to(device=env.device)
        ov_mask_d = ov_mask.to(device=env.device)
        ego_cmd = ov_cmd_d[ids] if len(ov_cmd_d) == env.num_envs else ov_cmd_d[:n_reset]
        ego_mask = ov_mask_d[ids] if len(ov_mask_d) == env.num_envs else ov_mask_d[:n_reset]
    elif train_ws_mix and override is None:
        ego_cmd, ego_mask = sample_ego_commands(
            n_reset,
            device=env.device,
            mode_probs=(0.65, 0.20, 0.15),
            stress_mode=stress_mode,
        )
    else:
        ego_cmd, ego_mask = sample_ego_commands(
            n_reset,
            device=env.device,
            mode_probs=(1.0, 0.0, 0.0),
            stress_mode=stress_mode,
        )

    if train_ws_mix and override is None:
        ws_mask = torch.rand(n_reset, device=env.device) < 0.50
        n_ws = int(ws_mask.sum().item())
        if n_ws > 0:
            oh_tmp = scenarios["oh_pose"]
            tote_tmp = scenarios["tote_init"]
            scenarios["init_base"] = scenarios["init_base"].clone()
            lo_x = (oh_tmp[ws_mask, 0] + 0.18).clamp(max=2.84)
            hi_x = (tote_tmp[ws_mask, 0] - 0.62).clamp(min=2.80, max=2.88)
            scenarios["init_base"][ws_mask, 0] = lo_x + torch.rand(n_ws, device=env.device) * (
                hi_x - lo_x
            ).clamp(min=0.02)
            scenarios["init_base"][ws_mask, 2] = torch.empty(n_ws, device=env.device).uniform_(
                -0.25, 0.25
            )

    origins = env.scene.env_origins[ids]
    id_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(n_reset, 4)

    for ent_name in ("workcell", "robot"):
        ent = env.scene[ent_name]
        if ent.is_mocap:
            ent.write_mocap_pose_to_sim(torch.cat((origins, id_quat), dim=-1), env_ids=ids)

    obs1 = scenarios["obs1_xy"]
    obs2 = scenarios["obs2_xy"]
    oh = scenarios["oh_pose"]
    goal = scenarios["goal_pose"]
    env.scene["bollard_1"].write_mocap_pose_to_sim(
        torch.cat(
            (
                origins + torch.cat((obs1, torch.zeros((n_reset, 1), device=env.device)), dim=-1),
                id_quat,
            ),
            dim=-1,
        ),
        env_ids=ids,
    )
    env.scene["bollard_2"].write_mocap_pose_to_sim(
        torch.cat(
            (
                origins + torch.cat((obs2, torch.zeros((n_reset, 1), device=env.device)), dim=-1),
                id_quat,
            ),
            dim=-1,
        ),
        env_ids=ids,
    )
    oh_center = torch.stack((oh[:, 0], oh[:, 1], oh[:, 3] + GANTRY_HALF_Z), dim=-1)
    env.scene["overhead_bridge"].write_mocap_pose_to_sim(
        torch.cat((origins + oh_center, _yaw_quat_wxyz(oh[:, 2])), dim=-1),
        env_ids=ids,
    )
    goal_center = torch.stack(
        (
            goal[:, 0],
            goal[:, 1],
            torch.full((n_reset,), WORKSTATION_TOP_Z + 0.002, device=env.device),
        ),
        dim=-1,
    )
    env.scene["goal_pad"].write_mocap_pose_to_sim(
        torch.cat((origins + goal_center, _yaw_quat_wxyz(goal[:, 2])), dim=-1),
        env_ids=ids,
    )

    robot = env.scene["robot"]
    wbc_term = env.action_manager.get_term("whole_body")
    q_init = robot.data.default_joint_pos[ids].clone()
    q_init[:, wbc_term._base_ids] = scenarios["init_base"]
    q_arm = wbc_term._home_q[None].expand(n_reset, -1).clone()
    if perturb_q:
        noise = torch.empty_like(q_arm).uniform_(-0.04, 0.04)
        noise[:, :6] *= 0.5
        q_arm = (q_arm + noise).clamp(wbc_term._kin.bounds[:, 0], wbc_term._kin.bounds[:, 1])
    q_init[:, wbc_term._joint_ids] = q_arm
    robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), env_ids=ids)

    # Reset true 6-DoF KLT tote resting slightly above tabletop (gravity settles ~0.5 mm)
    tote = env.scene["tote"]
    t_init = scenarios["tote_init"]
    t_pos = origins + torch.stack(
        (
            t_init[:, 0],
            t_init[:, 1],
            torch.full((n_reset,), TOTE_CENTER_Z + 0.0005, device=env.device),
        ),
        dim=-1,
    )
    t_quat = _yaw_quat_wxyz(t_init[:, 2])
    tote.write_root_link_pose_to_sim(torch.cat((t_pos, t_quat), dim=-1), env_ids=ids)
    tote.write_root_link_velocity_to_sim(torch.zeros((n_reset, 6), device=env.device), env_ids=ids)

    state["obs1_xy"][ids] = obs1
    state["obs2_xy"][ids] = obs2
    init_y = scenarios["init_base"][:, 1]
    o1_y = obs1[:, 1]
    o2_y = obs2[:, 1]
    s1 = torch.where(
        o1_y.abs() > 0.20,
        -torch.where(o1_y >= 0.0, 1.0, -1.0),
        torch.where(init_y >= o1_y, 1.0, -1.0),
    )
    av1 = (o1_y + s1 * 0.62).clamp(-0.82, 0.82)
    s2 = torch.where(
        o2_y.abs() > 0.20,
        -torch.where(o2_y >= 0.0, 1.0, -1.0),
        torch.where(av1 >= o2_y, 1.0, -1.0),
    )
    av2 = (o2_y + s2 * 0.62).clamp(-0.82, 0.82)
    state["avoid1_y"][ids] = av1
    state["avoid2_y"][ids] = av2
    state["oh_pose"][ids] = oh.detach()
    state["tote_init"][ids] = t_init.detach()
    state["goal_pose"][ids] = goal.detach()
    state["ego_cmd"][ids] = ego_cmd.detach()
    state["ego_mask"][ids] = ego_mask.detach()

    tote_err = _safe_norm(goal[:, :2] - t_init[:, :2])
    stand_x = (t_init[:, 0] - 0.44).clamp(2.96, 3.16)
    stand_y = (0.65 * t_init[:, 1] + 0.35 * goal[:, 1]).clamp(-0.44, 0.44)
    stand_xy = torch.stack((stand_x, stand_y), dim=-1)
    state["prev_tote_err"][ids] = tote_err.detach()
    state["prev_tote_yaw_err"][ids] = _wrap_angle(goal[:, 2] - t_init[:, 2]).abs().detach()
    state["prev_base_dist"][ids] = _safe_norm(stand_xy - scenarios["init_base"][:, :2]).detach()
    state["prev_pocket_d3"][ids] = 0.45
    state["just_reset_mask"][ids] = True
    state["ep_collided"][ids] = False
    state["ep_min_gantry_clear"][ids] = 1.0
    state["ep_max_roll_deg"][ids] = 0.0
    state["ep_power_sum"][ids] = 0.0
    state["ep_force_sum"][ids] = 0.0
    state["ep_peak_force"][ids] = 0.0
    state["ep_max_tilt_deg"][ids] = 0.0
    state["ep_ego_th_sum"][ids] = 0.0
    state["ep_ego_ee_sum"][ids] = 0.0
    state["ep_ego_base_sum"][ids] = 0.0
    state["ep_min_self_clear"][ids] = 1.0
    state["ep_cbf_active_steps"][ids] = 0.0
    state["ep_act_rate_sq_sum"][ids] = 0.0
    state["ep_act_jerk_sq_sum"][ids] = 0.0
    state["ep_joint_acc_sq_sum"][ids] = 0.0
    state["ep_joint_jerk_sq_sum"][ids] = 0.0
    state["prev_act_1"][ids] = 0.0
    state["prev_act_2"][ids] = 0.0
    state["prev_qd_1"][ids] = 0.0
    state["prev_qd_2"][ids] = 0.0
    state["ep_steps"][ids] = 0
    state["last_advance_step"] = int(getattr(env, "_sim_step_counter", 0))
    state["snapshot"] = {}

    env.sim.forward()


def _compute_snapshot(env) -> dict[str, torch.Tensor]:
    """Compute step-consistent Tri-Anchor kinematics, 6-DoF tote state, and contact wrenches."""
    state = ensure_industrial_state(env)
    step_id = int(getattr(env, "_sim_step_counter", 0))
    if state["snapshot"] and step_id == state["last_advance_step"]:
        return state["snapshot"]

    # Periodic mid-episode waypoint refresh for pure EGO_TELEOP training envs
    if (
        step_id > state["last_advance_step"]
        and step_id > 0
        and getattr(env, "_ego_override", None) is None
        and getattr(env, "_scenario_override", None) is None
    ):
        refresh = (
            (state["ego_mask"][:, 4] < 0.5)
            & (env.episode_length_buf > 0)
            & ((env.episode_length_buf % 70) == 0)
        )
        n_ref = int(refresh.sum().item())
        if n_ref > 0:
            new_cmd, new_mask = sample_ego_commands(
                n_ref, device=env.device, mode_probs=(0.0, 1.0, 0.0)
            )
            state["ego_cmd"][refresh] = new_cmd
            state["ego_mask"][refresh] = new_mask

    robot = env.scene["robot"]
    tote = env.scene["tote"]
    wbc = env.action_manager.get_term("whole_body")

    bpose = torch.nan_to_num(
        robot.data.joint_pos[:, wbc._base_ids], nan=0.0, posinf=0.0, neginf=0.0
    )
    by, byaw = bpose[:, 1], bpose[:, 2]
    bxy = bpose[:, :2]
    bvel_w = torch.nan_to_num(
        robot.data.joint_vel[:, wbc._base_ids], nan=0.0, posinf=0.0, neginf=0.0
    )
    bvel_b = torch.cat((_rotate_xy(bvel_w[:, :2], -byaw), bvel_w[:, 2:3]), dim=-1)

    q = torch.nan_to_num(robot.data.joint_pos[:, wbc._joint_ids], nan=0.0, posinf=0.0, neginf=0.0)
    qd = torch.nan_to_num(robot.data.joint_vel[:, wbc._joint_ids], nan=0.0, posinf=0.0, neginf=0.0)
    fk = wbc._kin.forward(q, include_bodies=True)
    sc_clear = wbc._sc.clearances(q).min(dim=-1).values
    sc_info = wbc.latest_self_collision
    cbf_delta_norm = sc_info["cbf_delta_norm"]
    cbf_active = sc_info["cbf_active"]
    shield_triggered = sc_info["shield_triggered"]

    ee_b = fk["ee_pos_b"]
    ee_xy_w = bxy[:, None, :] + _rotate_xy(ee_b[:, :, :2], byaw)
    ee_w = torch.cat((ee_xy_w, ee_b[:, :, 2:3]), dim=-1)

    thorax_rpy = rotmat_to_rpy(fk["thorax_rot_b"])
    ee_yaw_th = rotmat_to_rpy(fk["ee_rot_th"])[:, :, 2]

    sh_anchor_b = fk["anchors_body"][:, [6, 13], :2]
    sh_xy_w = bxy[:, None, :] + _rotate_xy(sh_anchor_b, byaw)

    head_b = fk["head_col_body"]
    head_xy_w = bxy + _rotate_xy(head_b[:, :2], byaw)
    head_top_z = head_b[:, 2] + HEAD_RADIUS

    # 6-DoF rigid-body KLT tote pose & velocity in env-local frame
    tote_pose_w = torch.nan_to_num(tote.data.root_link_pose_w, nan=0.0, posinf=0.0, neginf=0.0)
    tote_pos = tote_pose_w[:, :3] - env.scene.env_origins
    tote_quat_raw = tote_pose_w[:, 3:]
    id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device, dtype=tote_quat_raw.dtype)
    tote_quat = torch.where(
        (tote_quat_raw.norm(dim=-1, keepdim=True) < 1e-4),
        id_q.expand_as(tote_quat_raw),
        tote_quat_raw,
    )
    tote_rot = quat_to_rotmat(tote_quat)
    tote_rpy = rotmat_to_rpy(tote_rot)
    tpose = torch.cat((tote_pos[:, :2], tote_rpy[:, 2:3]), dim=-1)
    tote_up_z = tote_rot[:, 2, 2].clamp(-1.0, 1.0)
    tote_tilt_rad = torch.acos(tote_up_z)
    tote_z = tote_pos[:, 2]
    tvel_w = tote.data.root_link_vel_w
    tvel = torch.stack((tvel_w[:, 0], tvel_w[:, 1], tvel_w[:, 5]), dim=-1)

    # Tactile ContactSensor wrenches (negate sensor.data.force -> reaction ON primary body)
    sensors = env.scene.sensors
    base_rot_w = rpy_to_rotmat(
        torch.stack((torch.zeros_like(byaw), torch.zeros_like(byaw), byaw), dim=-1)
    )
    thorax_rot_w = base_rot_w @ fk["thorax_rot_b"]
    if "left_ee_tote" in sensors and "right_ee_tote" in sensors:
        f_on_L_w = torch.nan_to_num(
            -sensors["left_ee_tote"].data.force[:, 0, :], nan=0.0, posinf=120.0, neginf=-120.0
        )
        tau_on_L_w = torch.nan_to_num(
            -sensors["left_ee_tote"].data.torque[:, 0, :], nan=0.0, posinf=40.0, neginf=-40.0
        )
        f_on_R_w = torch.nan_to_num(
            -sensors["right_ee_tote"].data.force[:, 0, :], nan=0.0, posinf=120.0, neginf=-120.0
        )
        tau_on_R_w = torch.nan_to_num(
            -sensors["right_ee_tote"].data.torque[:, 0, :], nan=0.0, posinf=40.0, neginf=-40.0
        )
    else:
        zeros3 = torch.zeros((env.num_envs, 3), device=env.device)
        f_on_L_w = tau_on_L_w = f_on_R_w = tau_on_R_w = zeros3

    f_on_L_th = torch.bmm(f_on_L_w[:, None, :], thorax_rot_w).squeeze(1)
    f_on_R_th = torch.bmm(f_on_R_w[:, None, :], thorax_rot_w).squeeze(1)
    tau_on_L_th = torch.bmm(tau_on_L_w[:, None, :], thorax_rot_w).squeeze(1)
    tau_on_R_th = torch.bmm(tau_on_R_w[:, None, :], thorax_rot_w).squeeze(1)
    f_on_L_mag = _safe_norm(f_on_L_w)
    f_on_R_mag = _safe_norm(f_on_R_w)

    if "ee_table" in sensors:
        f_tbl_ee = torch.nan_to_num(
            -sensors["ee_table"].data.force, nan=0.0, posinf=120.0, neginf=-120.0
        )
        ee_table_force_mag = _safe_norm(f_tbl_ee).sum(dim=-1)
    else:
        ee_table_force_mag = torch.zeros(env.num_envs, device=env.device)

    if "tote_table" in sensors:
        tote_table_fz = torch.nan_to_num(
            -sensors["tote_table"].data.force[:, 0, 2], nan=23.74, posinf=120.0, neginf=0.0
        )
    else:
        tote_table_fz = torch.full((env.num_envs,), 23.74, device=env.device)

    obs1_xy, obs2_xy, oh_pose = state["obs1_xy"], state["obs2_xy"], state["oh_pose"]
    goal_pose = state["goal_pose"]

    c_base1 = _safe_norm(bxy - obs1_xy) - (BASE_RADIUS + BOLLARD_RADIUS)
    c_base2 = _safe_norm(bxy - obs2_xy) - (BASE_RADIUS + BOLLARD_RADIUS)
    c_hand1 = _safe_norm(ee_xy_w - obs1_xy[:, None, :]).amin(dim=-1) - (
        HAND_RADIUS + BOLLARD_RADIUS
    )
    c_hand2 = _safe_norm(ee_xy_w - obs2_xy[:, None, :]).amin(dim=-1) - (
        HAND_RADIUS + BOLLARD_RADIUS
    )
    c_sh1 = _safe_norm(sh_xy_w - obs1_xy[:, None, :]).amin(dim=-1) - (0.072 + BOLLARD_RADIUS)
    c_sh2 = _safe_norm(sh_xy_w - obs2_xy[:, None, :]).amin(dim=-1) - (0.072 + BOLLARD_RADIUS)
    min_bollard_clear = torch.minimum(
        torch.minimum(c_base1, c_base2),
        torch.minimum(torch.minimum(c_hand1, c_hand2), torch.minimum(c_sh1, c_sh2)),
    )
    c_rail = (CORRIDOR_HALF_Y - 0.10) - torch.maximum(
        by.abs() + BASE_RADIUS, ee_xy_w[:, :, 1].abs().amax(dim=-1) + HAND_RADIUS
    )

    head_rel_oh = _rotate_xy(head_xy_w - oh_pose[:, :2], -oh_pose[:, 2])
    gantry_dx = head_rel_oh[:, 0].abs() - (GANTRY_HALF_X + HEAD_RADIUS)
    gantry_dy = head_rel_oh[:, 1].abs() - (GANTRY_HALF_Y + HEAD_RADIUS)
    gantry_clear_z = oh_pose[:, 3] - head_top_z
    gantry_hit = (gantry_dx <= 0.0) & (gantry_dy <= 0.0) & (gantry_clear_z <= 0.0)
    gantry_band = ((0.52 - gantry_dx) / 0.26).clamp(0.0, 1.0) * (gantry_dy < 0.0).float()

    min_obs_clear = torch.minimum(min_bollard_clear, c_rail)
    collided = (min_bollard_clear <= 0.0) | gantry_hit
    tote_tipped = (tote_tilt_rad > 0.50) | (tote_z < WORKSTATION_TOP_Z - 0.05)

    goal_vec = goal_pose[:, :2] - tpose[:, :2]
    tote_pos_err = _safe_norm(goal_vec)
    tote_yaw_err = _wrap_angle(goal_pose[:, 2] - tpose[:, 2])
    stand_x = (tpose[:, 0] - 0.44).clamp(2.96, 3.16)
    stand_y = (0.65 * tpose[:, 1] + 0.35 * goal_pose[:, 1]).clamp(-0.44, 0.44)
    stand_xy = torch.stack((stand_x, stand_y), dim=-1)
    stand_dist = _safe_norm(stand_xy - bxy)

    pockets_local = torch.tensor([[0.0, TOTE_POCKET_Y], [0.0, -TOTE_POCKET_Y]], device=env.device)
    pockets_w_xy = tpose[:, None, :2] + _rotate_xy(
        pockets_local[None].expand(env.num_envs, 2, 2), tpose[:, 2]
    )
    pockets_w = torch.cat(
        (pockets_w_xy, torch.full((env.num_envs, 2, 1), 0.892, device=env.device)), dim=-1
    )
    hand_rear_dist = _safe_norm(ee_w - pockets_w).mean(dim=-1)
    pocket_xy_err = _safe_norm(ee_xy_w - pockets_w_xy)
    ee_rel_pocket_local = _rotate_xy(ee_xy_w - pockets_w_xy, -tpose[:, 2])
    ee_z = ee_w[:, :, 2]
    in_pocket = (
        (ee_rel_pocket_local[:, :, 0].abs() < 0.066)
        & (ee_rel_pocket_local[:, :, 1].abs() < 0.078)
        & (ee_z < 0.930)
        & (ee_z > 0.862)
    )
    both_seated = in_pocket[:, 0] & in_pocket[:, 1]
    pocket_err_xy_b = _rotate_xy(pockets_w_xy - ee_xy_w, -byaw)
    pocket_err_z = (0.892 - ee_z)[..., None]
    over_gate = ((0.046 - pocket_xy_err) / 0.026).clamp(0.0, 1.0)
    target_z = 1.005 * (1.0 - over_gate) + 0.892 * over_gate
    pocket_d3 = torch.sqrt(
        pocket_xy_err.square() + (1.5 * (ee_z - target_z)).square() + 1e-8
    ).mean(dim=-1)
    tg_body_xy = _rotate_xy(goal_vec, -byaw)
    tote_disp = _safe_norm(tpose[:, :2] - state["tote_init"][:, :2])

    docked = (
        (tote_pos_err <= SUCCESS_POS_ERR_M)
        & (tote_yaw_err.abs() <= SUCCESS_YAW_ERR_RAD)
        & (tote_tilt_rad <= 0.15)
        & ((tote_z - TOTE_CENTER_Z).abs() <= 0.03)
    )
    com_shift = _safe_norm(fk["com_body_xy"] - wbc.home_com_xy[None])
    roll_deg = torch.rad2deg(torch.maximum(q[:, 0].abs(), q[:, 4].abs()))

    # Compute Tri-Anchor tracking errors relative to ego_cmd
    ego_cmd = state["ego_cmd"]
    ego_mask = state["ego_mask"]
    base_des = ego_cmd[:, :3] * wbc.base_rate[None]
    ego_base_err = _safe_norm(bvel_b - base_des)

    th_pos_des, th_rot_des, _, _, _ = decode_thorax_setpoint(ego_cmd[:, 3:6], wbc.home_thorax_pos)
    ego_th_pos_err = _safe_norm(fk["thorax_pos_b"] - th_pos_des)
    ego_th_rot_err = _safe_norm(_anisotropic_err(th_rot_des, fk["thorax_rot_b"]))

    ee_pos_des_th, ee_yaw_des_th = decode_ee_thorax_setpoints(ego_cmd[:, 6:14], wbc.home_ee_th)
    ego_ee_pos_err = _safe_norm(fk["ee_pos_th"] - ee_pos_des_th)  # [B, 2]
    ego_ee_yaw_err = _wrap_angle(ee_yaw_th - ee_yaw_des_th).abs()  # [B, 2]

    act_frc = robot.data.actuator_force
    all_qd = robot.data.joint_vel
    if act_frc.shape == all_qd.shape:
        mech_power = (act_frc * all_qd).abs().sum(dim=-1)
    else:
        mech_power = (qd.square().sum(dim=-1) * 1.5).clamp(max=250.0)

    is_stepping = step_id > state["last_advance_step"] and step_id > 0
    dt_ctrl = 0.05
    cur_act = wbc.raw_action
    act_diff1 = cur_act - state["prev_act_1"]
    act_diff2 = cur_act - 2.0 * state["prev_act_1"] + state["prev_act_2"]
    qdd_est = (qd - state["prev_qd_1"]) / dt_ctrl
    qddd_est = (qd - 2.0 * state["prev_qd_1"] + state["prev_qd_2"]) / (dt_ctrl * dt_ctrl)
    has_prev1 = (state["ep_steps"] >= 1).float()
    has_prev2 = (state["ep_steps"] >= 2).float()
    act_rate_sq = act_diff1.square().mean(dim=-1) * has_prev1
    act_jerk_sq = act_diff2.square().mean(dim=-1) * has_prev2
    joint_acc_sq = qdd_est.square().mean(dim=-1) * has_prev1
    joint_jerk_sq = qddd_est.square().mean(dim=-1) * has_prev2

    if is_stepping:
        mask = (~state["just_reset_mask"]).float()
        delta_base = (state["prev_base_dist"] - stand_dist).clamp(-0.08, 0.08) * mask
        delta_tote = (state["prev_tote_err"] - tote_pos_err).clamp(-0.05, 0.05) * mask
        delta_tote_yaw = (
            (state["prev_tote_yaw_err"] - tote_yaw_err.abs()).clamp(-0.08, 0.08) * mask
        )
        delta_pocket = (state["prev_pocket_d3"] - pocket_d3).clamp(-0.06, 0.06) * mask
        state["just_reset_mask"].zero_()
        state["prev_base_dist"].copy_(stand_dist.detach())
        state["prev_tote_err"].copy_(tote_pos_err.detach())
        state["prev_tote_yaw_err"].copy_(tote_yaw_err.abs().detach())
        state["prev_pocket_d3"].copy_(pocket_d3.detach())
        state["ep_collided"].logical_or_(collided.detach())
        under = (gantry_dx <= 0.0) & (gantry_dy <= 0.0)
        state["ep_min_gantry_clear"].copy_(
            torch.where(
                under,
                torch.minimum(state["ep_min_gantry_clear"], gantry_clear_z),
                state["ep_min_gantry_clear"],
            ).detach()
        )
        state["ep_max_roll_deg"].copy_(torch.maximum(state["ep_max_roll_deg"], roll_deg).detach())
        state["ep_power_sum"].add_(mech_power.detach())

        mean_ee_f = 0.5 * (f_on_L_mag + f_on_R_mag)
        peak_ee_f = torch.maximum(f_on_L_mag, f_on_R_mag)
        tilt_deg = torch.rad2deg(tote_tilt_rad)
        state["ep_force_sum"].add_(mean_ee_f.detach())
        state["ep_peak_force"].copy_(torch.maximum(state["ep_peak_force"], peak_ee_f).detach())
        state["ep_max_tilt_deg"].copy_(torch.maximum(state["ep_max_tilt_deg"], tilt_deg).detach())
        state["ep_ego_th_sum"].add_(ego_th_pos_err.detach())
        state["ep_ego_ee_sum"].add_(ego_ee_pos_err.mean(dim=-1).detach())
        state["ep_ego_base_sum"].add_(ego_base_err.detach())
        state["ep_min_self_clear"].copy_(
            torch.minimum(state["ep_min_self_clear"], sc_clear).detach()
        )
        state["ep_cbf_active_steps"].add_(cbf_active.float().detach())
        state["ep_act_rate_sq_sum"].add_(act_rate_sq.detach())
        state["ep_act_jerk_sq_sum"].add_(act_jerk_sq.detach())
        state["ep_joint_acc_sq_sum"].add_(joint_acc_sq.detach())
        state["ep_joint_jerk_sq_sum"].add_(joint_jerk_sq.detach())
        state["prev_act_2"].copy_(state["prev_act_1"].detach())
        state["prev_act_1"].copy_(cur_act.detach())
        state["prev_qd_2"].copy_(state["prev_qd_1"].detach())
        state["prev_qd_1"].copy_(qd.detach())
        state["ep_steps"].add_(1)
        state["last_advance_step"] = step_id
    else:
        delta_base = torch.zeros_like(stand_dist)
        delta_tote = torch.zeros_like(tote_pos_err)
        delta_tote_yaw = torch.zeros_like(tote_pos_err)
        delta_pocket = torch.zeros_like(pocket_d3)

    snap = {
        "bpose": bpose,
        "bvel_b": bvel_b,
        "q": q,
        "qd": qd,
        "fk": fk,
        "thorax_rpy": thorax_rpy,
        "ee_yaw_th": ee_yaw_th,
        "tpose": tpose,
        "tvel": tvel,
        "tote_z": tote_z,
        "tote_tilt_rad": tote_tilt_rad,
        "tote_tipped": tote_tipped,
        "f_on_L_th": f_on_L_th,
        "f_on_R_th": f_on_R_th,
        "tau_on_L_th": tau_on_L_th,
        "tau_on_R_th": tau_on_R_th,
        "f_on_L_mag": f_on_L_mag,
        "f_on_R_mag": f_on_R_mag,
        "ee_table_force_mag": ee_table_force_mag,
        "tote_table_fz": tote_table_fz,
        "obs1_xy": obs1_xy,
        "obs2_xy": obs2_xy,
        "oh_pose": oh_pose,
        "goal_pose": goal_pose,
        "ego_cmd": ego_cmd,
        "ego_mask": ego_mask,
        "ego_base_err": ego_base_err,
        "ego_th_pos_err": ego_th_pos_err,
        "ego_th_rot_err": ego_th_rot_err,
        "ego_ee_pos_err": ego_ee_pos_err,
        "ego_ee_yaw_err": ego_ee_yaw_err,
        "head_top_z": head_top_z,
        "gantry_dx": gantry_dx,
        "gantry_clear_z": gantry_clear_z,
        "gantry_band": gantry_band,
        "gantry_hit": gantry_hit,
        "min_bollard_clear": min_bollard_clear,
        "min_obs_clear": min_obs_clear,
        "collided": collided,
        "stand_dist": stand_dist,
        "hand_rear_dist": hand_rear_dist,
        "pocket_xy_err": pocket_xy_err,
        "ee_z": ee_z,
        "in_pocket": in_pocket,
        "both_seated": both_seated,
        "pocket_err_xy_b": pocket_err_xy_b,
        "pocket_err_z": pocket_err_z,
        "pocket_d3": pocket_d3,
        "delta_pocket": delta_pocket,
        "tg_body_xy": tg_body_xy,
        "tote_disp": tote_disp,
        "tote_pos_err": tote_pos_err,
        "tote_yaw_err": tote_yaw_err,
        "docked": docked,
        "com_shift": com_shift,
        "roll_deg": roll_deg,
        "mech_power": mech_power,
        "crouch": wbc.crouch,
        "delta_base": delta_base,
        "delta_tote": delta_tote,
        "delta_tote_yaw": delta_tote_yaw,
        "min_self_clear": sc_clear,
        "cbf_active": cbf_active,
        "cbf_delta_norm": cbf_delta_norm,
        "shield_triggered": shield_triggered,
        "act_rate_sq": act_rate_sq,
        "act_jerk_sq": act_jerk_sq,
        "joint_acc_sq": joint_acc_sq,
        "joint_jerk_sq": joint_jerk_sq,
    }
    state["snapshot"] = snap
    return snap


def industrial_actor_obs(env) -> torch.Tensor:
    """Scale-normalized Tri-Anchor egocentric industrial & BFM prompt observation (138 dims)."""
    s = _compute_snapshot(env)
    wbc = env.action_manager.get_term("whole_body")
    bpose = s["bpose"]
    bxy, byaw = bpose[:, :2], bpose[:, 2]

    q_rel = (s["q"] - wbc._home_q[None]) / 0.5
    qd_scaled = s["qd"] / 2.0
    bvel_norm = s["bvel_b"] / wbc.base_rate[None]
    base_feat = torch.stack(
        (bpose[:, 0] / 4.0, bpose[:, 1], torch.sin(byaw), torch.cos(byaw) - 1.0), dim=-1
    )
    thorax_pos_rel = (s["fk"]["thorax_pos_b"] - wbc.home_thorax_pos[None]) / 0.25
    thorax_rpy = s["thorax_rpy"]
    ee_pos_th_rel = ((s["fk"]["ee_pos_th"] - wbc.home_ee_th[None]) / 0.30).reshape(-1, 6)
    ee_yaw_th = s["ee_yaw_th"]
    com_rel = (s["fk"]["com_body_xy"] - wbc.home_com_xy[None]) / 0.10
    ee_force_th = (torch.cat((s["f_on_L_th"], s["f_on_R_th"]), dim=-1) / 25.0).clamp(-3.0, 3.0)

    obs1_b = _rotate_xy(s["obs1_xy"] - bxy, -byaw)
    obs2_b = _rotate_xy(s["obs2_xy"] - bxy, -byaw)
    oh = s["oh_pose"]
    oh_b = _rotate_xy(oh[:, :2] - bxy, -byaw)
    oh_yaw_rel = _wrap_angle(oh[:, 2] - byaw)
    oh_feat = torch.cat(
        (
            oh_b,
            torch.sin(oh_yaw_rel)[:, None],
            (torch.cos(oh_yaw_rel) - 1.0)[:, None],
            ((oh[:, 3] - 1.48) * 4.0)[:, None],
            (s["gantry_clear_z"] * 3.0).clamp(-1.0, 2.0)[:, None],
            s["crouch"][:, None],
        ),
        dim=-1,
    )
    m_task = s["ego_mask"][:, 4:5]
    tpose = s["tpose"]
    tote_b = _rotate_xy(tpose[:, :2] - bxy, -byaw)
    ty_rel = _wrap_angle(tpose[:, 2] - byaw)
    tote_feat = (
        torch.cat(
            (tote_b / 2.0, torch.sin(ty_rel)[:, None], (torch.cos(ty_rel) - 1.0)[:, None]), dim=-1
        )
        * m_task
    )

    gpose = s["goal_pose"]
    goal_b = _rotate_xy(gpose[:, :2] - bxy, -byaw)
    gy_rel = _wrap_angle(gpose[:, 2] - byaw)
    goal_feat = (
        torch.cat(
            (goal_b / 2.0, torch.sin(gy_rel)[:, None], (torch.cos(gy_rel) - 1.0)[:, None]), dim=-1
        )
        * m_task
    )
    tg_vec_b = _rotate_xy(gpose[:, :2] - tpose[:, :2], -tpose[:, 2])
    tg_yaw = s["tote_yaw_err"]
    tg_feat = (
        torch.cat(
            (tg_vec_b / 0.4, torch.sin(tg_yaw)[:, None], (torch.cos(tg_yaw) - 1.0)[:, None]),
            dim=-1,
        )
        * m_task
    )
    pocket_feat = (
        (torch.cat((s["pocket_err_xy_b"], s["pocket_err_z"]), dim=-1) / 0.25)
        .clamp(-3.0, 3.0)
        .reshape(-1, 6)
        * m_task
    )
    tg_body_feat = (s["tg_body_xy"] / 0.35).clamp(-3.0, 3.0) * m_task
    ego_prompt = torch.cat((s["ego_cmd"], s["ego_mask"]), dim=-1)
    adm_mag = (
        _safe_norm(wbc.latest_cmd_anchors["adm_deflection_b"]).mean(dim=-1, keepdim=True) / 0.020
    ).clamp(0.0, 1.0)

    return torch.cat(
        (
            q_rel,  # 22 -> [0..22]
            qd_scaled,  # 22 -> [22..44]
            bvel_norm,  # 3 -> [44..47]
            base_feat,  # 4 -> [47..51]
            thorax_pos_rel,  # 3 -> [51..54]
            thorax_rpy,  # 3 -> [54..57]
            ee_pos_th_rel,  # 6 -> [57..63]
            ee_yaw_th,  # 2 -> [63..65]
            com_rel,  # 2 -> [65..67]
            ee_force_th,  # 6 -> [67..73]
            obs1_b,  # 2 -> [73..75]
            obs2_b,  # 2 -> [75..77]
            oh_feat,  # 7 -> [77..84]
            tote_feat,  # 4 -> [84..88]
            goal_feat,  # 4 -> [88..92]
            tg_feat,  # 4 -> [92..96]
            wbc.raw_action,  # 14 -> [96..110]
            pocket_feat,  # 6 -> [110..116]
            tg_body_feat,  # 2 -> [116..118]
            ego_prompt,  # 19 -> [118..137]
            adm_mag,  # 1 -> [137..138] -> total 138
        ),
        dim=-1,
    )


def industrial_critic_obs(env) -> torch.Tensor:
    """Privileged industrial observation (158 dims) with 6-DoF tote & contact loads."""
    actor = industrial_actor_obs(env)
    s = _compute_snapshot(env)
    m_t = s["ego_mask"][:, 4]
    priv = torch.stack(
        (
            s["min_bollard_clear"].clamp(-0.5, 2.0),
            s["gantry_clear_z"].clamp(-0.5, 1.0),
            s["gantry_band"],
            s["stand_dist"].clamp(0.0, 5.0) * m_t,
            s["hand_rear_dist"].clamp(0.0, 3.0) * m_t,
            s["tote_pos_err"].clamp(0.0, 2.0) * m_t,
            s["tote_yaw_err"] * m_t,
            s["tvel"][:, 0],
            s["tvel"][:, 1],
            s["tvel"][:, 2],
            s["com_shift"] * 10.0,
            s["docked"].float() * m_t,
            s["pocket_xy_err"].mean(dim=-1) * m_t,
            s["both_seated"].float() * m_t,
            (s["f_on_L_mag"] / 25.0).clamp(0.0, 4.0),
            (s["f_on_R_mag"] / 25.0).clamp(0.0, 4.0),
            (s["tote_table_fz"] / 25.0).clamp(-1.0, 4.0),
            s["tote_tilt_rad"],
            (s["ee_table_force_mag"] / 25.0).clamp(0.0, 3.0),
            (s["tote_z"] - TOTE_CENTER_Z).clamp(-0.3, 0.3),
        ),
        dim=-1,
    )
    return torch.cat((actor, priv), dim=-1)


def terminated_by_collision(env, *, enable_term: bool = True) -> torch.Tensor:
    """Terminate training rollouts early upon bollard/gantry collision or flipped tote."""
    if not enable_term or getattr(env, "_scenario_override", None) is not None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    s = _compute_snapshot(env)
    return (s["collided"] | s["tote_tipped"]) & (env.episode_length_buf > 4)


def reward_aisle_transit(env) -> torch.Tensor:
    """Guide base through aisle slalom toward behind-tote workstation staging pose."""
    s = _compute_snapshot(env)
    m_task = s["ego_mask"][:, 4]
    ws_mask = (s["bpose"][:, 0] > s["oh_pose"][:, 0] + 0.22).float()
    prox = 0.05 * ws_mask * torch.exp(-2.5 * s["stand_dist"])
    yaw_align = 0.04 * (torch.cos(_wrap_angle(s["bpose"][:, 2] - 0.5 * s["goal_pose"][:, 2])) - 1.0)
    return m_task * (2.5 * s["delta_base"] + prox + yaw_align)


def reward_gantry_duck_and_stand(env) -> torch.Tensor:
    """Proactively crouch thorax under overhead gantry, then stand upright in task mode."""
    s = _compute_snapshot(env)
    m_task = s["ego_mask"][:, 4]
    duck_intrude = -3.5 * s["gantry_band"] * torch.relu(0.10 - s["gantry_clear_z"])
    under_moving = (s["gantry_dx"] <= 0.06).float() * (s["bvel_b"][:, 0] > 0.05).float()
    duck_ok = 0.25 * under_moving * torch.sigmoid((s["gantry_clear_z"] - 0.06) * 20.0)
    post_stand = -0.45 * s["crouch"] * (s["bpose"][:, 0] > s["oh_pose"][:, 0] + 0.26).float()
    return duck_intrude + m_task * (duck_ok + post_stand)


def reward_bimanual_engagement(env) -> torch.Tensor:
    """Dense two-phase funnel guiding tactile paddles over rim then down into KLT pockets."""
    s = _compute_snapshot(env)
    m_task = s["ego_mask"][:, 4]
    ws_active = ((s["bpose"][:, 0] > s["oh_pose"][:, 0] + 0.20) & (s["crouch"] < 0.15)).float()
    prog_p = 6.5 * s["delta_pocket"]
    prox_p = (
        0.25 * torch.exp(-4.5 * s["pocket_d3"])
        + 0.30 * s["in_pocket"].float().mean(dim=-1)
        + 0.55 * s["both_seated"].float()
    )
    return m_task * ws_active * (prog_p + prox_p)


def reward_tote_docking(env) -> torch.Tensor:
    """Seated-gated 6-DoF push progress, tactile contact quality, and tilt suppression."""
    s = _compute_snapshot(env)
    m_task = s["ego_mask"][:, 4]
    err = s["tote_pos_err"]
    yerr = s["tote_yaw_err"].abs()
    t_speed = _safe_norm(s["tvel"][:, :2])
    ctrl_gate = (s["both_seated"] | s["docked"]).float()

    unseated_bump = -0.35 * (1.0 - ctrl_gate) * t_speed.clamp(max=0.6)
    prog = ctrl_gate * (14.0 * s["delta_tote"] + 4.0 * s["delta_tote_yaw"])
    pos_f = 0.45 * torch.exp(-6.0 * err) + 0.95 * torch.exp(-24.0 * err)
    yaw_f = (0.20 + 0.40 * torch.exp(-8.0 * err)) * torch.exp(-8.0 * yerr)
    settle = 2.20 * s["docked"].float() * torch.exp(-3.0 * t_speed)

    # Encourage gentle bilateral form-closure wall contact during pushing, penalize tilt/slam
    bilateral_touch = ((s["f_on_L_mag"] > 1.2) & (s["f_on_R_mag"] > 1.2)).float()
    touch_ok = 0.14 * ctrl_gate * (1.0 - s["docked"].float()) * bilateral_touch
    tilt_pen = -2.2 * s["tote_tilt_rad"]
    force_spike_pen = -0.025 * (
        torch.relu(s["f_on_L_mag"] - 32.0) + torch.relu(s["f_on_R_mag"] - 32.0)
    )
    return m_task * (
        unseated_bump + prog + ctrl_gate * (pos_f + yaw_f + settle) + touch_ok + tilt_pen
    ) + force_spike_pen


def reward_tri_anchor_ego_tracking(env) -> torch.Tensor:
    """Reward accurate tracking of active Base, Thorax, and Thorax-frame EE ego anchors."""
    s = _compute_snapshot(env)
    m = s["ego_mask"]
    m_base, m_th, m_l, m_r = m[:, 0], m[:, 1], m[:, 2], m[:, 3]

    r_base = m_base * (1.10 * torch.exp(-4.0 * s["ego_base_err"]) - 0.55 * s["ego_base_err"])
    r_th = m_th * (
        1.20 * torch.exp(-12.0 * s["ego_th_pos_err"])
        + 0.55 * torch.exp(-5.0 * s["ego_th_rot_err"])
        - 1.80 * s["ego_th_pos_err"]
    )
    r_l = m_l * (
        0.95 * torch.exp(-12.0 * s["ego_ee_pos_err"][:, 0])
        + 0.25 * torch.exp(-5.0 * s["ego_ee_yaw_err"][:, 0])
        - 1.40 * s["ego_ee_pos_err"][:, 0]
    )
    r_r = m_r * (
        0.95 * torch.exp(-12.0 * s["ego_ee_pos_err"][:, 1])
        + 0.25 * torch.exp(-5.0 * s["ego_ee_yaw_err"][:, 1])
        - 1.40 * s["ego_ee_pos_err"][:, 1]
    )
    # Stronger tracking emphasis when pure EGO_TELEOP is active (m_task == 0)
    teleop_scale = torch.where(m[:, 4] < 0.5, 1.5, 0.45)
    return teleop_scale * (r_base + r_th + r_l + r_r)


def reward_safety_and_stability(env) -> torch.Tensor:
    """Penalize obstacle/self-collision proximity, sway, high forces, and multi-order jerk."""
    s = _compute_snapshot(env)
    wbc = env.action_manager.get_term("whole_body")
    obs_prox = -0.60 * (torch.relu(0.10 - s["min_obs_clear"]) / 0.10).square()
    hit_pen = -6.0 * s["collided"].float() - 4.0 * s["tote_tipped"].float()
    table_jam = -0.06 * torch.relu(s["ee_table_force_mag"] - 6.0)
    # Self-collision barrier awareness (stay clear of CBF boundary without fighting docking)
    sc_prox = -0.45 * (torch.relu(0.004 - s["min_self_clear"]) / 0.004).square()
    cbf_pen = -0.04 * s["cbf_delta_norm"].clamp(max=2.0)
    sway_pen = -0.05 * (s["com_shift"] / 0.065).square() - 0.02 * (s["roll_deg"] / 4.5).square()
    power_pen = -0.00035 * s["mech_power"]
    # Multi-order trajectory smoothness penalties (balanced with mm-scale docking precision)
    rate_pen = (
        -0.025 * s["act_rate_sq"]
        - 0.025 * s["act_jerk_sq"]
        - 0.0006 * s["joint_acc_sq"].clamp(max=25.0)
        - 0.000010 * s["joint_jerk_sq"].clamp(max=2500.0)
        - 0.002 * wbc.raw_action.square().mean(dim=-1)
    )
    teleop_reg = -0.035 * (1.0 - s["ego_mask"][:, 4]) * wbc.raw_action.square().mean(dim=-1)
    return (
        obs_prox
        + hit_pen
        + table_jam
        + sc_prox
        + cbf_pen
        + sway_pen
        + power_pen
        + rate_pen
        + teleop_reg
    )
