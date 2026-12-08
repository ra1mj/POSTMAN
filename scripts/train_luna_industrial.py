"""Train & evaluate 2,048-env Tri-Anchor 6-DoF Contact FlashSAC on Luna 680 Industrial Cell."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

import postman.tasks  # noqa: F401
from postman.tasks.industrial_cell.ego_bridge import (
    EE_THORAX_OFFSET,
    EGO_OBS_SLICE_INDICES,
    IND_BASE_RATE,
    sample_ego_commands,
)
from postman.tasks.industrial_cell.env_cfgs import luna680_industrial_cell_env_cfg
from postman.tasks.industrial_cell.flash_sac import FlashSACAgent, FlashSACConfig
from postman.tasks.industrial_cell.mdp import _compute_snapshot, sample_industrial_scenarios
from postman.tasks.industrial_cell.self_collision import check_exact_mujoco_self_collision

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/luna_industrial_cell"


def _noisy_pocket_explore(a_obs: torch.Tensor, noise_std: float = 0.14) -> torch.Tensor:
    """Actor-obs-only Tri-Anchor exploratory controller for replay warmup coverage."""
    dev = a_obs.device
    n = a_obs.shape[0]
    byaw_sin = a_obs[:, 49]
    oh_dx_b = a_obs[:, 77]
    crouch = a_obs[:, 83]
    mask_task = a_obs[:, 136] > 0.5
    ws_ready = mask_task & (oh_dx_b < -0.22) & (byaw_sin.abs() < 0.6) & (crouch < 0.08)

    tote_b = a_obs[:, 84:86] * 2.0
    t_yaw = torch.atan2(a_obs[:, 86], a_obs[:, 87] + 1.0)
    g_yaw = torch.atan2(a_obs[:, 90], a_obs[:, 91] + 1.0)
    tg_yaw = torch.atan2(a_obs[:, 94], a_obs[:, 95] + 1.0)

    pL = a_obs[:, 110:113] * 0.25
    pR = a_obs[:, 113:116] * 0.25
    tg_b = a_obs[:, 116:118] * 0.35
    hrL = a_obs[:, 57:60] * 0.30
    hrR = a_obs[:, 60:63] * 0.30
    ez_L = 0.892 - pL[:, 2]
    ez_R = 0.892 - pR[:, 2]
    in_p = (
        (pL[:, :2].norm(dim=-1) < 0.078)
        & (pR[:, :2].norm(dim=-1) < 0.078)
        & (ez_L < 0.928)
        & (ez_R < 0.928)
    )

    vx_ws = ((tote_b[:, 0] - 0.42) * 2.6).clamp(-0.8, 1.0)
    vy_ws = (tote_b[:, 1] * 2.6).clamp(-1.0, 1.0)
    wz_ws = (2.2 * torch.where(in_p, g_yaw, t_yaw)).clamp(-1.0, 1.0)

    aligned_xy = (pL[:, :2].norm(dim=-1) < 0.028) & (pR[:, :2].norm(dim=-1) < 0.028)
    keep_down = aligned_xy | in_p
    dz_L = torch.where(keep_down, pL[:, 2] - 0.002, 1.005 - ez_L)
    dz_R = torch.where(keep_down, pR[:, 2] - 0.002, 1.005 - ez_R)

    rot_L = torch.stack((-torch.cos(t_yaw), -torch.sin(t_yaw)), dim=-1) * (
        0.12 * tg_yaw[:, None]
    ).clamp(-0.04, 0.04)
    rot_R = -rot_L
    push = (tg_b * 1.15).clamp(-0.20, 0.22)
    dxy_L = pL[:, :2] + torch.where(in_p[:, None], push + rot_L, torch.zeros_like(push))
    dxy_R = pR[:, :2] + torch.where(in_p[:, None], push + rot_R, torch.zeros_like(push))

    des_L = torch.stack(
        (hrL[:, 0] + dxy_L[:, 0], hrL[:, 1] + dxy_L[:, 1], hrL[:, 2] + dz_L), dim=-1
    )
    des_R = torch.stack(
        (hrR[:, 0] + dxy_R[:, 0], hrR[:, 1] + dxy_R[:, 1], hrR[:, 2] + dz_R), dim=-1
    )
    off_scale = torch.tensor(EE_THORAX_OFFSET, device=dev)
    bias_L = torch.tensor([0.04, -0.21, 0.20], device=dev)
    bias_R = torch.tensor([0.04, 0.21, 0.20], device=dev)
    raw_L = (des_L / off_scale) - bias_L
    raw_R = (des_R / off_scale) - bias_R

    act = torch.zeros((n, 14), device=dev)
    act[:, 0] = torch.where(ws_ready, vx_ws, 0.0)
    act[:, 1] = torch.where(ws_ready, vy_ws, 0.0)
    act[:, 2] = torch.where(ws_ready, wz_ws, 0.0)
    act[:, 6:9] = torch.where(ws_ready[:, None], raw_L.clamp(-1.0, 1.0), 0.0)
    act[:, 10:13] = torch.where(ws_ready[:, None], raw_R.clamp(-1.0, 1.0), 0.0)
    if noise_std > 0.0:
        scale = torch.where(mask_task, noise_std, 0.08)[:, None]
        act = (act + torch.randn_like(act) * scale).clamp(-1.0, 1.0)
    return act


def evaluate_policy(
    *,
    num_episodes: int,
    device: str,
    seed: int,
    policy_kind: str,
    checkpoint: Path | None,
    stress_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate deterministic policy across held-out wide-domain 6-DoF industrial scenarios."""
    prior_only = policy_kind == "nominal_guide"
    cfg = luna680_industrial_cell_env_cfg(
        play=False,
        stress_mode=stress_mode,
        prior_only=prior_only,
        visual_meshes=False,
    )
    cfg.scene.num_envs = num_episodes
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    scenarios = sample_industrial_scenarios(
        num_episodes, device=device, stress_mode=stress_mode, rng_seed=seed
    )
    env._scenario_override = scenarios

    policy_fn: Callable[[Any], torch.Tensor]
    venv: RslRlVecEnvWrapper | None = None
    if policy_kind == "nominal_guide":
        obs, _ = env.reset()
        policy_fn = lambda _o: torch.zeros(  # noqa: E731
            (num_episodes, env.action_manager.total_action_dim), device=device
        )
    elif policy_kind == "flashsac":
        assert checkpoint is not None
        obs, _ = env.reset()
        agent = FlashSACAgent.load(checkpoint, num_envs=num_episodes, device=device)
        policy_fn = lambda o: agent.act_inference(o["actor"])  # noqa: E731
    elif policy_kind == "ppo":
        assert checkpoint is not None
        venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
        rl_cfg = dataclasses.asdict(load_rl_cfg("Postman-Luna680-IndustrialCell"))
        rl_cfg["logger"] = "tensorboard"
        runner = MjlabOnPolicyRunner(venv, rl_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        ppo_pi = runner.get_inference_policy(device=device)
        obs = venv.get_observations()
        policy_fn = ppo_pi
    else:
        raise ValueError(f"unknown policy_kind: {policy_kind}")

    max_steps = int(round(cfg.episode_length_s / (cfg.decimation * cfg.sim.mujoco.timestep)))
    ep_return = torch.zeros(num_episodes, device=device)
    ever_collided = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    final_state: dict[str, torch.Tensor] = {}
    sampled_q: list[np.ndarray] = []
    wbc = env.action_manager.get_term("whole_body")

    with torch.inference_mode():
        for step_i in range(max_steps):
            actions = policy_fn(obs)
            if venv is not None:
                obs, rew, _, _ = venv.step(actions)
            else:
                obs, rew, _, _, _ = env.step(actions)
            ep_return += rew
            ever_collided |= env._industrial_state["ep_collided"]
            if step_i % 20 == 0:
                q_sub = env.scene["robot"].data.joint_pos[: min(num_episodes, 32), wbc._joint_ids]
                sampled_q.append(q_sub.cpu().numpy())
            if step_i == max_steps - 2:
                final_snap = _compute_snapshot(env)
                st = env._industrial_state
                final_state = {
                    "ep_collided": ever_collided.clone() | st["ep_collided"].clone(),
                    "ep_min_gantry_clear": st["ep_min_gantry_clear"].clone(),
                    "ep_max_roll_deg": st["ep_max_roll_deg"].clone(),
                    "ep_power_sum": st["ep_power_sum"].clone(),
                    "ep_force_sum": st["ep_force_sum"].clone(),
                    "ep_peak_force": st["ep_peak_force"].clone(),
                    "ep_max_tilt_deg": st["ep_max_tilt_deg"].clone(),
                    "ep_min_self_clear": st["ep_min_self_clear"].clone(),
                    "ep_cbf_active_steps": st["ep_cbf_active_steps"].clone(),
                    "ep_act_rate_sq_sum": st["ep_act_rate_sq_sum"].clone(),
                    "ep_act_jerk_sq_sum": st["ep_act_jerk_sq_sum"].clone(),
                    "ep_joint_acc_sq_sum": st["ep_joint_acc_sq_sum"].clone(),
                    "ep_joint_jerk_sq_sum": st["ep_joint_jerk_sq_sum"].clone(),
                    "ep_steps": st["ep_steps"].clone(),
                    "tote_pos_err": final_snap["tote_pos_err"].clone(),
                    "tote_yaw_err": final_snap["tote_yaw_err"].clone(),
                    "docked": final_snap["docked"].clone(),
                }

    docked = final_state["docked"]
    collided = final_state["ep_collided"]
    success = docked & (~collided)
    pos_mm = (final_state["tote_pos_err"] * 1000.0).cpu().numpy()
    yaw_deg = np.rad2deg(final_state["tote_yaw_err"].abs().cpu().numpy())
    min_oh_cm = (final_state["ep_min_gantry_clear"] * 100.0).cpu().numpy()
    roll_deg = final_state["ep_max_roll_deg"].cpu().numpy()
    steps = final_state["ep_steps"].clamp(min=1).float()
    power_w = (final_state["ep_power_sum"] / steps).cpu().numpy()
    mean_frc_n = (final_state["ep_force_sum"] / steps).cpu().numpy()
    peak_frc_n = final_state["ep_peak_force"].cpu().numpy()
    tilt_deg = final_state["ep_max_tilt_deg"].cpu().numpy()
    min_self_mm = (final_state["ep_min_self_clear"] * 1000.0).cpu().numpy()
    cbf_rate = (final_state["ep_cbf_active_steps"] / steps).cpu().numpy()
    act_rate_rms = torch.sqrt(final_state["ep_act_rate_sq_sum"] / steps).cpu().numpy()
    act_jerk_rms = torch.sqrt(final_state["ep_act_jerk_sq_sum"] / steps).cpu().numpy()
    joint_acc_rms = torch.sqrt(final_state["ep_joint_acc_sq_sum"] / steps).cpu().numpy()
    joint_jerk_rms = torch.sqrt(final_state["ep_joint_jerk_sq_sum"] / steps).cpu().numpy()

    exact_sc = check_exact_mujoco_self_collision(
        np.concatenate(sampled_q, axis=0) if sampled_q else np.zeros((0, 22))
    )

    env.close()
    return {
        "episodes": int(num_episodes),
        "success_rate": float(success.float().mean().item()),
        "docked_rate": float(docked.float().mean().item()),
        "collision_rate": float(collided.float().mean().item()),
        "median_tote_pos_err_mm": float(np.median(pos_mm)),
        "p90_tote_pos_err_mm": float(np.percentile(pos_mm, 90)),
        "median_tote_yaw_err_deg": float(np.median(yaw_deg)),
        "min_gantry_clearance_cm": float(np.min(min_oh_cm)),
        "p05_gantry_clearance_cm": float(np.percentile(min_oh_cm, 5)),
        "median_gantry_clearance_cm": float(np.median(min_oh_cm)),
        "max_roll_sway_deg": float(np.max(roll_deg)),
        "mean_ee_contact_force_n": float(np.mean(mean_frc_n)),
        "p95_ee_contact_force_n": float(np.percentile(peak_frc_n, 95)),
        "max_tote_tilt_deg": float(np.max(tilt_deg)),
        "mean_power_w": float(np.mean(power_w)),
        "mean_return": float(ep_return.mean().item()),
        "min_self_clearance_mm": float(np.min(min_self_mm)),
        "p05_self_clearance_mm": float(np.percentile(min_self_mm, 5)),
        "cbf_active_rate": float(np.mean(cbf_rate)),
        "exact_mujoco_self_collision_rate": float(exact_sc["collision_rate"]),
        "exact_mujoco_max_pen_mm": float(exact_sc["max_penetration_mm"]),
        "action_rate_rms": float(np.mean(act_rate_rms)),
        "action_jerk_rms": float(np.mean(act_jerk_rms)),
        "joint_acc_rms_rad_s2": float(np.mean(joint_acc_rms)),
        "joint_jerk_rms_rad_s3": float(np.mean(joint_jerk_rms)),
    }


def evaluate_ego_tracking(
    *,
    num_episodes: int,
    device: str,
    seed: int,
    checkpoint: Path,
) -> dict[str, Any]:
    """Evaluate Tri-Anchor BFM/HoloMotion tracking accuracy and SuperMimic dynamics errors."""
    torch.manual_seed(seed)
    cfg = luna680_industrial_cell_env_cfg(
        play=True, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_episodes
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    scenarios = sample_industrial_scenarios(
        num_episodes, device=device, stress_mode=False, rng_seed=seed
    )
    # Place robots cleanly in the clear bay ahead of tabletop obstacle so pure EGO agility shows
    scenarios["oh_pose"][:, 0] = 2.20
    scenarios["init_base"][:, 0] = torch.empty(num_episodes, device=device).uniform_(2.80, 2.94)
    scenarios["init_base"][:, 1] = torch.empty(num_episodes, device=device).uniform_(-0.20, 0.20)
    scenarios["init_base"][:, 2] = torch.empty(num_episodes, device=device).uniform_(-0.18, 0.18)
    scenarios["tote_init"][:, 0] = 3.58
    env._scenario_override = scenarios

    def _sample_bay_ego(bp: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        cmd, mask = sample_ego_commands(num_episodes, device=device, mode_probs=(0.0, 1.0, 0.0))
        if bp is None:
            vx = torch.empty(num_episodes, device=device).uniform_(-0.16, 0.16)
            vy = torch.empty(num_episodes, device=device).uniform_(-0.20, 0.20)
        else:
            vx = (
                (2.86 - bp[:, 0]).clamp(-0.16, 0.16)
                + torch.empty(num_episodes, device=device).uniform_(-0.05, 0.05)
            ).clamp(-0.18, 0.18)
            vy = (
                (-0.6 * bp[:, 1]).clamp(-0.18, 0.18)
                + torch.empty(num_episodes, device=device).uniform_(-0.08, 0.08)
            ).clamp(-0.22, 0.22)
        cmd[:, 0] = vx * mask[:, 0]
        cmd[:, 1] = vy * mask[:, 0]
        cmd[:, 2] = torch.empty(num_episodes, device=device).uniform_(-0.30, 0.30) * mask[:, 0]
        return cmd, mask

    ego_cmd, ego_mask = _sample_bay_ego()
    env._ego_override = (ego_cmd, ego_mask)

    obs, _ = env.reset()
    agent = FlashSACAgent.load(checkpoint, num_envs=num_episodes, device=device)

    base_errs, th_pos_errs, th_rot_errs, ee_pos_errs, ee_yaw_errs = [], [], [], [], []
    dyn_force_errs, dyn_pos_errs = [], []
    ever_collided = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    nan_env_mask = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    ego_idx = list(EGO_OBS_SLICE_INDICES)

    eval_steps = 165
    with torch.inference_mode():
        for step_i in range(eval_steps):
            if step_i in (55, 110):
                bp = env._industrial_state["snapshot"]["bpose"]
                new_cmd, new_mask = _sample_bay_ego(bp=bp)
                env._industrial_state["ego_cmd"].copy_(new_cmd)
                env._industrial_state["ego_mask"].copy_(new_mask)
                obs["actor"][:, 118:132] = new_cmd
                obs["actor"][:, 132:137] = new_mask

            act = agent.act_inference(obs["actor"])
            pred_dyn = (
                agent.predict_ego_dynamics(obs["actor"], act)
                if agent.ego_head is not None
                else None
            )
            next_obs, _, _, _, _ = env.step(act)
            nan_env_mask |= ~torch.isfinite(env.scene["robot"].data.joint_pos).all(dim=-1)
            snap = _compute_snapshot(env)
            ever_collided |= env._industrial_state["ep_collided"]

            # Measure steady tracking errors after 1.6s settling per command stage
            if (step_i % 55) >= 32:
                m = snap["ego_mask"]
                if m[:, 0].any():
                    base_errs.append(snap["ego_base_err"][m[:, 0] > 0.5] * 1000.0)
                if m[:, 1].any():
                    th_pos_errs.append(snap["ego_th_pos_err"][m[:, 1] > 0.5] * 1000.0)
                    th_rot_errs.append(
                        torch.rad2deg(snap["ego_th_rot_err"][m[:, 1] > 0.5])
                    )
                if m[:, 2].any() and m[:, 3].any():
                    both = (m[:, 2] > 0.5) & (m[:, 3] > 0.5)
                    ee_pos_errs.append(snap["ego_ee_pos_err"][both].reshape(-1) * 1000.0)
                    ee_yaw_errs.append(torch.rad2deg(snap["ego_ee_yaw_err"][both].reshape(-1)))

            if pred_dyn is not None:
                actual_dyn = next_obs["actor"][:, ego_idx]
                # Positions in th/base normalized by 0.25 / 0.30; forces normalized by 25 N
                th_diff_mm = (pred_dyn[:, 3:6] - actual_dyn[:, 3:6]).abs().mean() * 250.0
                ee_diff_mm = (pred_dyn[:, 6:12] - actual_dyn[:, 6:12]).abs().mean() * 300.0
                dyn_pos_errs.append(0.5 * (th_diff_mm + ee_diff_mm))
                f_mae = (pred_dyn[:, 12:18] - actual_dyn[:, 12:18]).abs().mean() * 25.0
                dyn_force_errs.append(f_mae)

            obs = next_obs

    env.close()
    base_cat = torch.cat(base_errs) if base_errs else torch.zeros(1)
    th_p_cat = torch.cat(th_pos_errs) if th_pos_errs else torch.zeros(1)
    th_r_cat = torch.cat(th_rot_errs) if th_rot_errs else torch.zeros(1)
    ee_p_cat = torch.cat(ee_pos_errs) if ee_pos_errs else torch.zeros(1)
    ee_y_cat = torch.cat(ee_yaw_errs) if ee_yaw_errs else torch.zeros(1)
    return {
        "episodes": int(num_episodes),
        "nan_episodes": int(nan_env_mask.sum().item()),
        "base_vel_err_mms": float(base_cat.mean().item()),
        "median_base_vel_err_mms": float(base_cat.median().item()),
        "thorax_pos_err_mm": float(th_p_cat.mean().item()),
        "median_thorax_pos_err_mm": float(th_p_cat.median().item()),
        "thorax_rot_err_deg": float(th_r_cat.mean().item()),
        "ee_thorax_pos_err_mm": float(ee_p_cat.mean().item()),
        "median_ee_thorax_pos_err_mm": float(ee_p_cat.median().item()),
        "ee_yaw_err_deg": float(ee_y_cat.mean().item()),
        "ego_dyn_pos_mae_mm": (
            float(torch.stack(dyn_pos_errs).mean().item()) if dyn_pos_errs else 0.0
        ),
        "ego_dyn_force_mae_n": (
            float(torch.stack(dyn_force_errs).mean().item()) if dyn_force_errs else 0.0
        ),
        "collision_rate": float(ever_collided.float().mean().item()),
        "base_rate_mps_norm": list(IND_BASE_RATE),
    }


def evaluate_adversarial_self_collision(
    *,
    num_episodes: int = 64,
    steps: int = 120,
    device: str = "cuda:0",
    seed: int = 20261207,
) -> dict[str, Any]:
    """Brutal adversarial self-collision stress test verified by exact MuJoCo STL hulls."""
    torch.manual_seed(seed)
    cfg = luna680_industrial_cell_env_cfg(
        play=True, stress_mode=True, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_episodes
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    adv_cmd = torch.empty((num_episodes, 14), device=device).uniform_(-1.0, 1.0)
    adv_mask = torch.ones((num_episodes, 5), device=device)
    adv_mask[:, 4] = 0.0
    # Quarter 1: slam both arms inward/backward into torso while maximally crouching & pitching
    q1 = num_episodes // 4
    adv_cmd[:q1, 3:6] = torch.tensor([-1.0, 1.0, 1.0], device=device)
    adv_cmd[:q1, 6:10] = torch.tensor([-1.0, -1.0, -1.0, 1.0], device=device)
    adv_cmd[:q1, 10:14] = torch.tensor([-1.0, 1.0, -1.0, -1.0], device=device)
    # Quarter 2: cross left and right arms across midline into each other & head
    adv_cmd[q1 : 2 * q1, 3:6] = torch.tensor([-0.6, -1.0, -1.0], device=device)
    adv_cmd[q1 : 2 * q1, 6:10] = torch.tensor([-0.4, -1.0, 1.0, -1.0], device=device)
    adv_cmd[q1 : 2 * q1, 10:14] = torch.tensor([-0.4, 1.0, 1.0, 1.0], device=device)
    env._ego_override = (adv_cmd, adv_mask)
    env.reset()

    wbc = env.action_manager.get_term("whole_body")
    sampled_q: list[np.ndarray] = []
    min_cap_mm = 1e9
    shield_steps = 0
    with torch.inference_mode():
        for t in range(steps):
            if t % 30 == 0 and t > 0:
                env._industrial_state["ego_cmd"].uniform_(-1.0, 1.0)
            act = torch.empty((num_episodes, 14), device=device).uniform_(-1.0, 1.0)
            env.step(act)
            min_cap_mm = min(
                min_cap_mm, float(wbc.latest_self_collision["min_clearance"].min().item() * 1000.0)
            )
            shield_steps += int(wbc.latest_self_collision["shield_triggered"].sum().item())
            if t % 4 == 0:
                q_np = env.scene["robot"].data.joint_pos[:, wbc._joint_ids].cpu().numpy()
                sampled_q.append(q_np)
    env.close()
    all_q = np.concatenate(sampled_q, axis=0)
    exact = check_exact_mujoco_self_collision(all_q)
    return {
        "episodes": int(num_episodes),
        "steps": int(steps),
        "checked_poses": int(exact["checked_poses"]),
        "exact_mujoco_colliding_poses": int(exact["colliding_poses"]),
        "exact_mujoco_self_collision_rate": float(exact["collision_rate"]),
        "exact_mujoco_max_pen_mm": float(exact["max_penetration_mm"]),
        "min_capsule_clearance_mm": round(min_cap_mm, 2),
        "shield_interventions": int(shield_steps),
    }


def train_flashsac(
    *,
    out_dir: Path,
    num_envs: int,
    interaction_steps: int,
    eval_every: int,
    seed: int,
    eval_seed: int,
    resume_from: Path | None = None,
    caps_temporal_weight: float = 0.015,
    caps_spatial_weight: float = 0.010,
    caps_spatial_std: float = 0.025,
) -> tuple[Path, dict[str, Any]]:
    """Train asymmetric off-policy Tri-Anchor FlashSAC + SuperMimic EgoDynamicsHead."""
    cfg = luna680_industrial_cell_env_cfg(
        play=False, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs_dict, _ = env.reset()
    env.episode_length_buf = torch.randint(
        0, 60, (num_envs,), device="cuda:0", dtype=env.episode_length_buf.dtype
    )

    lr_kwargs: dict[str, Any] = {}
    if resume_from is not None:
        lr_kwargs = {
            "lr_init": 2.0e-5,
            "lr_peak": 7.5e-5,
            "lr_end": 1.5e-5,
            "lr_warmup_steps": 120,
        }

    sac_cfg = FlashSACConfig(
        actor_obs_dim=int(obs_dict["actor"].shape[-1]),
        critic_obs_dim=int(obs_dict["critic"].shape[-1]),
        action_dim=int(env.action_manager.total_action_dim),
        seed=seed,
        n_step=3,
        gamma=0.985,
        actor_num_blocks=2,
        actor_hidden_dim=256,
        critic_num_blocks=2,
        critic_hidden_dim=512,
        critic_num_bins=101,
        buffer_max_length=2_500_000 if num_envs >= 2048 else 1_500_000,
        buffer_min_length=max(65_536, num_envs * 32),
        sample_batch_size=2048,
        lr_decay_steps=max(2000, (interaction_steps - 128) * 4),
        amp_dtype="bfloat16",
        ego_slice_indices=EGO_OBS_SLICE_INDICES,
        ego_dyn_hidden_dim=256,
        caps_temporal_weight=caps_temporal_weight,
        caps_spatial_weight=caps_spatial_weight,
        caps_spatial_std=caps_spatial_std,
        **lr_kwargs,
    )
    agent = FlashSACAgent(sac_cfg, num_envs=num_envs, device="cuda:0")
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cuda:0", weights_only=False)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.target_critic.load_state_dict(ckpt["target_critic"])
        if agent.ego_head is not None and ckpt.get("ego_head") is not None:
            agent.ego_head.load_state_dict(ckpt["ego_head"])
        with torch.no_grad():
            agent.log_temp.copy_(ckpt["log_temp"].to(agent.device))
        agent.reward_norm.load_state_dict(ckpt["reward_norm"])
        agent.update_step = 0
        print(f"[FlashSAC] Warm-started weights from {resume_from}")

    history: list[dict[str, float]] = []
    step_offset = 0.0
    env_offset = 0.0
    metrics_path = out_dir / "training_metrics.json"
    if resume_from is not None and metrics_path.is_file():
        prev_doc = json.loads(metrics_path.read_text())
        prior_hist = list(prev_doc.get("flashsac", {}).get("history", []))
        if prior_hist:
            step_offset = max(float(h.get("step", 0.0)) for h in prior_hist)
            env_offset = max(float(h.get("env_steps", 0.0)) for h in prior_hist)
            history.extend(prior_hist)

    done_mask = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    warmup_mean = torch.zeros((num_envs, sac_cfg.action_dim), device="cuda:0")
    warmup_std = torch.full((num_envs, sac_cfg.action_dim), 0.30, device="cuda:0")
    ep_succ_buf: deque[float] = deque(maxlen=2048)
    ep_coll_buf: deque[float] = deque(maxlen=2048)
    ep_ego_ee_buf: deque[float] = deque(maxlen=2048)
    best_score = -1e9
    best_ckpt = out_dir / "flashsac_best.pt"
    latest_ckpt = out_dir / "flashsac_latest.pt"
    last_info: dict[str, float] = {}

    print(
        f"[FlashSAC] Tri-Anchor 6-DoF Contact ({num_envs} envs x {interaction_steps} steps = "
        f"{num_envs * interaction_steps:,} RL steps on cuda:0 BF16)..."
    )
    t0 = time.perf_counter()
    for step_idx in range(1, interaction_steps + 1):
        a_obs = obs_dict["actor"]
        c_obs = obs_dict["critic"]
        if resume_from is not None:
            action = agent.act_training(a_obs, done_mask)
        elif agent.can_update():
            action = agent.act_training(a_obs, done_mask)
            if step_idx <= 3000:
                qtr = num_envs // 4
                action[:qtr] = _noisy_pocket_explore(a_obs[:qtr], noise_std=0.12)
        else:
            half = num_envs // 2
            action = agent.noise.sample(warmup_mean, warmup_std, done_mask)
            action[:half] = _noisy_pocket_explore(a_obs[:half], noise_std=0.14)

        next_obs_dict, rew, term, trunc, _ = env.step(action)
        done_now = term.bool() | trunc.bool()
        next_a = next_obs_dict["actor"].clone()
        next_c = next_obs_dict["critic"].clone()
        if done_now.any():
            st = env._industrial_state
            next_a[done_now] = st["final_actor_obs"][done_now]
            next_c[done_now] = st["final_critic_obs"][done_now]
            task_done = done_now & (st["ego_mask"][:, 4] > 0.5)
            ego_done = done_now & (st["ego_mask"][:, 4] < 0.5)
            if task_done.any():
                ep_succ_buf.extend(st["last_ep_success"][task_done].float().tolist())
            if ego_done.any():
                ep_ego_ee_buf.extend((st["last_ep_ego_ee_err"][ego_done] * 1000.0).tolist())
            ep_coll_buf.extend(st["last_ep_collided"][done_now].float().tolist())

        if (
            torch.isfinite(a_obs).all()
            and torch.isfinite(rew).all()
            and torch.isfinite(next_a).all()
            and torch.isfinite(next_c).all()
        ):
            agent.store_transition(
                actor_obs=a_obs,
                critic_obs=c_obs,
                action=action,
                reward=rew,
                terminated=term,
                truncated=trunc,
                next_actor_obs=next_a,
                next_critic_obs=next_c,
            )
        obs_dict = next_obs_dict
        done_mask = done_now

        if agent.can_update():
            agent.cfg.actor_bc_alpha = (
                0.0 if resume_from is not None else 0.05 * max(0.0, 1.0 - step_idx / 2500.0)
            )
            need_sync = step_idx % 250 == 0
            for u_i in range(4):
                info = agent.update(sync_metrics=(need_sync and u_i == 3))
                if info:
                    last_info = info

        if step_idx % 250 == 0:
            elapsed = time.perf_counter() - t0
            tot_steps = step_idx * num_envs
            recent_s = float(np.mean(ep_succ_buf)) * 100.0 if ep_succ_buf else 0.0
            recent_c = float(np.mean(ep_coll_buf)) * 100.0 if ep_coll_buf else 0.0
            recent_ee = float(np.mean(ep_ego_ee_buf)) if ep_ego_ee_buf else 0.0
            print(
                f"[FlashSAC {step_idx:5d}/{interaction_steps}] env_steps={tot_steps:>10,} "
                f"sps={tot_steps / elapsed:6.0f} q={last_info.get('critic_loss', 0):.3f} "
                f"ego={last_info.get('ego_dyn_loss', 0):.3f} "
                f"task_succ={recent_s:5.1f}% ee_lag={recent_ee:4.1f}mm coll={recent_c:4.1f}%"
            )

        if step_idx % eval_every == 0 or step_idx == interaction_steps:
            agent.save(latest_ckpt)
            metrics = evaluate_policy(
                num_episodes=256,
                device="cuda:0",
                seed=eval_seed + 99,
                policy_kind="flashsac",
                checkpoint=latest_ckpt,
                stress_mode=False,
            )
            metrics["env_steps"] = float(step_idx * num_envs) + env_offset
            metrics["step"] = float(step_idx) + step_offset
            history.append(metrics)
            score = (
                metrics["success_rate"]
                - 2.0 * metrics["collision_rate"]
                - 5.0 * metrics["exact_mujoco_self_collision_rate"]
                - 0.02 * max(0.0, -metrics["min_gantry_clearance_cm"])
                - 8e-4 * metrics["median_tote_pos_err_mm"]
                - 5e-4 * metrics["median_tote_yaw_err_deg"]
                - 1e-3 * max(0.0, metrics["max_tote_tilt_deg"] - 4.0)
                - 0.08 * metrics["action_rate_rms"]
                - 0.08 * metrics["action_jerk_rms"]
            )
            print(
                f"  -> [Eval @ {step_idx * num_envs:,} steps] "
                f"succ={metrics['success_rate'] * 100:5.1f}% "
                f"coll={metrics['collision_rate'] * 100:4.2f}% "
                f"sc={metrics['exact_mujoco_self_collision_rate'] * 100:4.2f}% "
                f"pos={metrics['median_tote_pos_err_mm']:5.2f}mm "
                f"yaw={metrics['median_tote_yaw_err_deg']:4.2f}deg "
                f"act_r={metrics['action_rate_rms']:.3f} "
                f"j_jerk={metrics['joint_jerk_rms_rad_s3']:.2f} "
                f"oh_min={metrics['min_gantry_clearance_cm']:4.2f}cm"
            )
            if score >= best_score:
                best_score = score
                shutil.copy2(latest_ckpt, best_ckpt)

    if latest_ckpt.is_file():
        latest_ckpt.unlink()

    train_sec = time.perf_counter() - t0
    total_ctrl_steps = interaction_steps * num_envs
    env.close()
    return best_ckpt, {
        "train_seconds": train_sec,
        "total_ctrl_steps": total_ctrl_steps,
        "ctrl_steps_per_sec": total_ctrl_steps / max(train_sec, 1e-6),
        "phys_steps_per_sec": (total_ctrl_steps * 5.0) / max(train_sec, 1e-6),
        "updates": agent.update_step,
        "history": history,
    }


def train_ppo(
    *,
    out_dir: Path,
    num_envs: int,
    iterations: int,
    seed: int,
    eval_seed: int,
) -> tuple[Path, dict[str, Any]]:
    """Train matched-budget RSL-RL PPO comparison baseline on same expanded domain."""
    ckpt_dir = out_dir / "ppo_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = luna680_industrial_cell_env_cfg(
        play=False, stress_mode=False, prior_only=False, visual_meshes=False
    )
    cfg.scene.num_envs = num_envs
    rl_cfg = load_rl_cfg("Postman-Luna680-IndustrialCell")
    tcfg = dataclasses.asdict(rl_cfg)
    tcfg["seed"] = seed
    tcfg["logger"] = "tensorboard"
    tcfg["max_iterations"] = iterations
    tcfg["save_interval"] = max(25, iterations // 6)

    print(f"[PPO] Launching matched wide-domain PPO ({num_envs} envs x {iterations} iters)...")
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    env.episode_length_buf = torch.randint(
        0, 60, (num_envs,), device="cuda:0", dtype=env.episode_length_buf.dtype
    )
    runner = MjlabOnPolicyRunner(venv, tcfg, log_dir=str(ckpt_dir), device="cuda:0")
    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    train_sec = time.perf_counter() - t0
    final_ckpt = ckpt_dir / f"model_{iterations}.pt"
    runner.save(str(final_ckpt))
    env.close()

    total_ctrl_steps = iterations * num_envs * tcfg["num_steps_per_env"]
    history: list[dict[str, float]] = []
    best_score = -1e9
    best_ckpt = out_dir / "ppo_best.pt"
    ckpts = sorted(
        ckpt_dir.glob("model_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
    )
    for cp in ckpts:
        it_str = cp.stem.split("_")[1]
        if not it_str.isdigit() or int(it_str) == 0:
            continue
        it_num = int(it_str)
        metrics = evaluate_policy(
            num_episodes=128,
            device="cuda:0",
            seed=eval_seed + 99,
            policy_kind="ppo",
            checkpoint=cp,
            stress_mode=False,
        )
        metrics["env_steps"] = float(it_num * num_envs * tcfg["num_steps_per_env"])
        metrics["iteration"] = float(it_num)
        history.append(metrics)
        score = (
            metrics["success_rate"]
            - 2.0 * metrics["collision_rate"]
            - 1e-4 * metrics["median_tote_pos_err_mm"]
        )
        if score >= best_score:
            best_score = score
            shutil.copy2(cp, best_ckpt)

    return best_ckpt, {
        "train_seconds": train_sec,
        "total_ctrl_steps": total_ctrl_steps,
        "ctrl_steps_per_sec": total_ctrl_steps / max(train_sec, 1e-6),
        "phys_steps_per_sec": (total_ctrl_steps * 5.0) / max(train_sec, 1e-6),
        "history": history,
    }


def _plot_comparison_curves(
    sac_hist: list[dict[str, float]],
    ppo_hist: list[dict[str, float]],
    out_png: Path,
    *,
    num_envs: int = 2048,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=170)
    if sac_hist:
        x_s = [h["env_steps"] / 1e6 for h in sac_hist]
        ax1.plot(
            x_s,
            [h["success_rate"] * 100 for h in sac_hist],
            "o-",
            color="#0284c7",
            lw=2.4,
            label="Tri-Anchor FlashSAC (%)",
        )
        ax2.plot(
            x_s,
            [h["median_tote_pos_err_mm"] for h in sac_hist],
            "o-",
            color="#059669",
            lw=2.4,
            label="FlashSAC 6-DoF Median Err (mm)",
        )
    if ppo_hist:
        x_p = [h["env_steps"] / 1e6 for h in ppo_hist]
        ax1.plot(
            x_p,
            [h["success_rate"] * 100 for h in ppo_hist],
            "s--",
            color="#d97706",
            lw=2.0,
            label="RSL-RL PPO (%)",
        )
        ax2.plot(
            x_p,
            [h["median_tote_pos_err_mm"] for h in ppo_hist],
            "s--",
            color="#dc2626",
            lw=2.0,
            label="RSL-RL PPO Median Err (mm)",
        )

    ax1.set_title("Tri-Anchor 6-DoF Industrial Cell Success Rate")
    ax1.set_xlabel(f"Environment Steps (Millions, {num_envs:,} GPU Envs)")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.axhline(55.0, color="#64748b", ls=":", lw=1.4, label="55 mm Dock Threshold")
    ax2.set_title("6-DoF KLT Tote Docking Error (Real Gravity + Tactile Paddles)")
    ax2.set_xlabel("Environment Steps (Millions)")
    ax2.set_ylabel("Median Position Error (mm)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=("flashsac", "ppo", "both"), default="flashsac")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--flashsac-steps", "--sac-steps", type=int, default=15000)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--ppo-iters", type=int, default=192)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261201)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--caps-temporal-weight", type=float, default=0.015)
    parser.add_argument("--caps-spatial-weight", type=float, default=0.010)
    parser.add_argument("--caps-spatial-std", type=float, default=0.025)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sac_ckpt = out_dir / "flashsac_best.pt"
    ppo_ckpt = out_dir / "ppo_best.pt"
    if not args.eval_only:
        sac_meta: dict[str, Any] = {"history": []}
        ppo_meta: dict[str, Any] = {"history": []}
        metrics_path = out_dir / "training_metrics.json"
        if metrics_path.is_file():
            prev_doc = json.loads(metrics_path.read_text())
            if args.algo == "flashsac" and "ppo" in prev_doc:
                ppo_meta = prev_doc["ppo"]
            if args.algo == "ppo" and "flashsac" in prev_doc:
                sac_meta = prev_doc["flashsac"]

        if args.algo in ("flashsac", "both"):
            sac_ckpt, sac_meta = train_flashsac(
                out_dir=out_dir,
                num_envs=args.num_envs,
                interaction_steps=args.flashsac_steps,
                eval_every=args.eval_every,
                seed=args.seed,
                eval_seed=args.eval_seed,
                resume_from=args.resume_from,
                caps_temporal_weight=args.caps_temporal_weight,
                caps_spatial_weight=args.caps_spatial_weight,
                caps_spatial_std=args.caps_spatial_std,
            )
        if args.algo in ("ppo", "both"):
            ppo_ckpt, ppo_meta = train_ppo(
                out_dir=out_dir,
                num_envs=args.num_envs,
                iterations=args.ppo_iters,
                seed=args.seed,
                eval_seed=args.eval_seed,
            )

        _plot_comparison_curves(
            sac_meta.get("history", []),
            ppo_meta.get("history", []),
            out_dir / "training_curve.png",
            num_envs=args.num_envs,
        )
        (out_dir / "training_metrics.json").write_text(
            json.dumps({"flashsac": sac_meta, "ppo": ppo_meta}, indent=2)
        )

    summary: dict[str, Any] = {
        "task_id": "Postman-Luna680-IndustrialCell",
        "backend": "mujoco_warp (cuda:0)",
        "domain_envelope": {
            "init_x": [-0.30, 0.20],
            "init_y": [-0.42, 0.42],
            "init_yaw": [-0.42, 0.42],
            "obs1_y": [-0.38, 0.38],
            "obs2_y": [-0.38, 0.38],
            "oh_z_bottom": [1.44, 1.62],
            "oh_yaw": [-0.16, 0.16],
            "tote_x": [3.42, 3.50],
            "tote_y": [-0.40, 0.40],
            "tote_yaw": [-0.40, 0.40],
            "goal_x": [3.62, 3.76],
            "goal_y": [-0.46, 0.46],
            "goal_yaw": [-0.28, 0.28],
            "tote_friction_scale": [0.70, 1.40],
            "tote_mass_scale_e2a": [0.74, 1.43],
        },
        "eval_seed": args.eval_seed,
        "nominal_wbc_guide": evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="nominal_guide",
            checkpoint=None,
            stress_mode=False,
        ),
    }
    if ppo_ckpt.is_file():
        summary["rsl_rl_ppo_wide"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="ppo",
            checkpoint=ppo_ckpt,
            stress_mode=False,
        )
    if sac_ckpt.is_file():
        summary["flash_sac_wide"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed,
            policy_kind="flashsac",
            checkpoint=sac_ckpt,
            stress_mode=False,
        )
        summary["flash_sac_extreme_dr"] = evaluate_policy(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed + 1000,
            policy_kind="flashsac",
            checkpoint=sac_ckpt,
            stress_mode=True,
        )
        summary["flash_sac_ego_tracking"] = evaluate_ego_tracking(
            num_episodes=args.eval_episodes,
            device="cuda:0",
            seed=args.eval_seed + 2000,
            checkpoint=sac_ckpt,
        )
    summary["adversarial_self_collision_stress_test"] = evaluate_adversarial_self_collision(
        num_episodes=64,
        steps=120,
        device="cuda:0",
        seed=args.eval_seed + 3000,
    )

    eval_path = out_dir / "evaluation.json"
    eval_path.write_text(json.dumps(summary, indent=2))
    print(f"[Done] Wrote {eval_path}")
    printable = {k: v for k, v in summary.items() if isinstance(v, dict | int | str)}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
