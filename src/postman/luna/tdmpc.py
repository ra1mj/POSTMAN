"""TD-MPC style physics-residual world model and knot-interpolated MPPI for Luna 680."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .mbrl_env import (
    ACTION_DIM,
    BASE_SMOOTH_ALPHA,
    EPISODE,
    HAND_OFFSET,
    JOINT_SCALE,
    MBRL_JOINT_RATE,
    OBS_DIM,
    CpuLunaMbrlEnv,
    WarpLunaMbrlEnv,
    _compute_home_geometry,
    analytical_step_reward_torch,
    coupled_base_assist_prior_torch,
    make_scenarios,
    reactive_wbc_action,
    rotate_xy_torch,
    safety_barrier_torch,
    wrap_angle_torch,
)
from .model import BASE_RATE, DT, HOME, JOINTS, LunaModel, default_urdf
from .supermimic import atomic_json

TDMPC_FORMAT = "postman-luna-tdmpc-v3"
RESIDUAL_DIM = 61
RESIDUAL_SCALES = (
    (22, 0.25),   # dq_norm
    (22, 0.80),   # dqd_norm
    (3, 0.50),    # dtwist_norm
    (6, 0.40),    # dhands_rel
    (2, 0.15),    # dbox_xy
    (1, 0.25),    # dbox_yaw
    (2, 0.60),    # dbox_v
    (2, 0.40),    # dcom_rel
    (1, 0.25),    # dhead_drop
)
MILESTONES = (512_000, 1_536_000, 3_072_000)


def _ln_mlp(
    in_dim: int, h1: int, h2: int, out_dim: int, *, zero_last: bool = False
) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, h1),
        nn.LayerNorm(h1),
        nn.ELU(),
        nn.Linear(h1, h2),
        nn.LayerNorm(h2),
        nn.ELU(),
        nn.Linear(h2, out_dim),
    )
    if zero_last:
        nn.init.uniform_(net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(net[-1].bias)
    return net


def se2_advect_torch(xy: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor,
                     dyaw: torch.Tensor) -> torch.Tensor:
    """Transform body-frame 2D points under planar ego-motion (dx, dy, dyaw)."""
    rx = xy[..., 0] - dx
    ry = xy[..., 1] - dy
    c, s = torch.cos(dyaw), torch.sin(dyaw)
    return torch.stack((c * rx + s * ry, -s * rx + c * ry), dim=-1)


def interpolate_knots_torch(knots: torch.Tensor, horizon: int) -> torch.Tensor:
    """Clamped C1 Catmull-Rom spline interpolation from [..., K, A] knots to [..., horizon, A]."""
    num_knots = knots.shape[-2]
    if num_knots == 1:
        return knots.expand(*knots.shape[:-2], horizon, knots.shape[-1])
    pos = torch.linspace(0.0, float(num_knots - 1), horizon, device=knots.device, dtype=knots.dtype)
    i0 = pos.floor().long().clamp(max=num_knots - 2)
    u = (pos - i0.to(knots.dtype)).view(*([1] * (knots.ndim - 2)), horizon, 1)
    im1 = (i0 - 1).clamp(min=0)
    i1 = i0 + 1
    ip2 = (i0 + 2).clamp(max=num_knots - 1)
    pm1 = knots.index_select(-2, im1)
    p0 = knots.index_select(-2, i0)
    p1 = knots.index_select(-2, i1)
    p2 = knots.index_select(-2, ip2)
    u2 = u * u
    u3 = u2 * u
    poly = 0.5 * (
        2.0 * p0
        + (-pm1 + p1) * u
        + (2.0 * pm1 - 5.0 * p0 + 4.0 * p1 - p2) * u2
        + (-pm1 + 3.0 * p0 - 3.0 * p1 + p2) * u3
    )
    return poly.clamp(-1.0, 1.0)


class PhysicsResidualWorldModel(nn.Module):
    """Analytical SE(2) + joint integration prior augmented with twin residual MLPs."""

    def __init__(self, robot: LunaModel):
        super().__init__()
        home_hands, _, _ = _compute_home_geometry(robot)
        bounds_norm = (robot.bounds - HOME[:, None]) / JOINT_SCALE
        scales = np.concatenate(
            [np.full(count, value, dtype=np.float32) for count, value in RESIDUAL_SCALES]
        )
        obs_weights = np.concatenate(
            (
                np.full(22, 2.0, dtype=np.float32),   # q_norm
                np.full(22, 1.0, dtype=np.float32),   # qd_norm
                np.full(3, 1.5, dtype=np.float32),    # twist_norm
                np.full(6, 4.0, dtype=np.float32),    # hands_rel
                np.full(3, 4.0, dtype=np.float32),    # goal_rel
                np.full(2, 4.0, dtype=np.float32),    # obs_rel
                np.full(6, 4.0, dtype=np.float32),    # box_rel
                np.full(2, 1.0, dtype=np.float32),    # com_rel
                np.zeros(2, dtype=np.float32),        # is_push, phase_rem
                np.full(2, 4.0, dtype=np.float32),    # obs2_rel
                np.full(2, 4.0, dtype=np.float32),    # oh_rel_xy
                np.full(2, 3.0, dtype=np.float32),    # oh_rot
                np.zeros(1, dtype=np.float32),        # oh_z_ref
                np.full(1, 3.0, dtype=np.float32),    # head_drop_norm
                np.zeros(1, dtype=np.float32),        # is_gauntlet
            )
        )
        self.register_buffer("home_q", torch.as_tensor(HOME, dtype=torch.float32))
        self.register_buffer("home_hands", torch.as_tensor(home_hands, dtype=torch.float32))
        self.register_buffer("hand_offset", torch.as_tensor(HAND_OFFSET, dtype=torch.float32))
        self.register_buffer("joint_rate", torch.as_tensor(MBRL_JOINT_RATE, dtype=torch.float32))
        self.register_buffer("base_rate", torch.as_tensor(BASE_RATE, dtype=torch.float32))
        self.register_buffer("q_norm_low", torch.as_tensor(bounds_norm[:, 0], dtype=torch.float32))
        self.register_buffer("q_norm_high", torch.as_tensor(bounds_norm[:, 1], dtype=torch.float32))
        self.register_buffer("res_scales", torch.as_tensor(scales, dtype=torch.float32))
        self.register_buffer("obs_weights", torch.as_tensor(obs_weights, dtype=torch.float32))

        self.dyn_1 = _ln_mlp(OBS_DIM + ACTION_DIM, 256, 256, RESIDUAL_DIM, zero_last=True)
        self.dyn_2 = _ln_mlp(OBS_DIM + ACTION_DIM, 256, 256, RESIDUAL_DIM, zero_last=True)
        self.reward_head = _ln_mlp(OBS_DIM * 2 + ACTION_DIM, 192, 96, 1, zero_last=True)

    def analytical_prior(self, obs: torch.Tensor, action: torch.Tensor) -> dict[str, torch.Tensor]:
        q_norm = obs[:, 0:22]
        qd_norm = obs[:, 22:44]
        twist_norm = obs[:, 44:47]
        hands_rel = obs[:, 47:53]
        goal_rel = obs[:, 53:56]
        obs_rel = obs[:, 56:58]
        box_rel = obs[:, 58:64]
        com_rel = obs[:, 64:66]
        flags = obs[:, 66:68]
        obs2_rel = obs[:, 68:70]
        oh_rel_xy = obs[:, 70:72]
        oh_rot = obs[:, 72:74]
        oh_z_ref = obs[:, 74:75]
        head_drop = obs[:, 75:76]
        is_gauntlet = obs[:, 76]

        u_base = action[:, :3].clamp(-1.0, 1.0)
        assist = coupled_base_assist_prior_torch(
            obs, action, self.home_hands, self.hand_offset, self.base_rate
        )
        u_eff = (u_base + assist).clamp(-1.0, 1.0)
        next_twist = (1.0 - BASE_SMOOTH_ALPHA) * twist_norm + BASE_SMOOTH_ALPHA * u_eff
        v_mid = 0.5 * (twist_norm + next_twist) * self.base_rate
        dxy = v_mid[:, :2] * DT
        dyaw = v_mid[:, 2] * DT

        next_qd = 0.65 * qd_norm
        next_q = q_norm + 0.5 * (qd_norm + next_qd) * (self.joint_rate * DT / JOINT_SCALE)
        u_hands = action[:, 3:9].clamp(-1.0, 1.0).reshape(-1, 2, 3)
        target_hands_rel = (u_hands * self.hand_offset[None, None] * 2.0).reshape(-1, 6)
        next_hands = hands_rel + 0.35 * (target_hands_rel - hands_rel)

        next_goal_xy = se2_advect_torch(goal_rel[:, :2], dxy[:, 0], dxy[:, 1], dyaw)
        next_goal_yaw = wrap_angle_torch(goal_rel[:, 2] - dyaw)
        next_goal = torch.cat((next_goal_xy, next_goal_yaw[:, None]), dim=-1)
        next_obs_xy = se2_advect_torch(obs_rel, dxy[:, 0], dxy[:, 1], dyaw)

        next_obs2_xy = is_gauntlet[:, None] * se2_advect_torch(obs2_rel, dxy[:, 0], dxy[:, 1], dyaw)
        next_oh_xy = is_gauntlet[:, None] * se2_advect_torch(oh_rel_xy, dxy[:, 0], dxy[:, 1], dyaw)
        oh_yaw_prior = torch.atan2(oh_rot[:, 0], oh_rot[:, 1] + 1.0) - dyaw
        next_oh_rot = is_gauntlet[:, None] * torch.stack(
            (torch.sin(oh_yaw_prior), torch.cos(oh_yaw_prior) - 1.0), dim=-1
        )
        target_drop = 1.0896 * action[:, 9:10].clamp(0.0, 1.0)
        prior_drop = head_drop + 0.30 * (target_drop - head_drop)

        box_v_b = box_rel[:, 4:6]
        box_pos_old = box_rel[:, :2] + 0.85 * DT * box_v_b
        next_box_xy = se2_advect_torch(box_pos_old, dxy[:, 0], dxy[:, 1], dyaw)
        next_box_v = rotate_xy_torch(0.72 * box_v_b, -dyaw)
        box_yaw_prior = torch.atan2(box_rel[:, 2], box_rel[:, 3] + 1.0) - dyaw

        is_push = flags[:, 0]
        next_flags = torch.stack(
            (is_push, (flags[:, 1] - 1.0 / float(EPISODE)).clamp(0.0, 1.0)), dim=-1
        )
        return {
            "q": next_q,
            "qd": next_qd,
            "twist": next_twist,
            "hands": next_hands,
            "goal": next_goal,
            "obs": next_obs_xy,
            "box_xy": next_box_xy,
            "box_yaw": box_yaw_prior,
            "box_v": next_box_v,
            "com": 0.85 * com_rel,
            "flags": next_flags,
            "obs2": next_obs2_xy,
            "oh_xy": next_oh_xy,
            "oh_rot": next_oh_rot,
            "oh_z_ref": oh_z_ref,
            "head_drop": prior_drop,
            "is_gauntlet": is_gauntlet[:, None],
        }

    def compose(self, prior: dict[str, torch.Tensor], raw_residual: torch.Tensor) -> torch.Tensor:
        res = self.res_scales * torch.tanh(raw_residual)
        dq, dqd, dtwist, dhands, dbox_xy, dbox_yaw, dbox_v, dcom, ddrop = res.split(
            (22, 22, 3, 6, 2, 1, 2, 2, 1), dim=-1
        )
        q_next = (prior["q"] + dq).clamp(self.q_norm_low, self.q_norm_high)
        qd_next = (prior["qd"] + dqd).clamp(-6.0, 6.0)
        twist_next = (prior["twist"] + dtwist).clamp(-6.0, 6.0)
        hands_next = (prior["hands"] + dhands).clamp(-6.0, 6.0)
        com_next = (prior["com"] + dcom).clamp(-6.0, 6.0)
        head_drop_next = (prior["head_drop"] + ddrop).clamp(0.0, 1.30)

        is_push = prior["flags"][:, 0:1]
        box_xy = prior["box_xy"] + dbox_xy
        box_yaw = wrap_angle_torch(prior["box_yaw"] + dbox_yaw.squeeze(-1))
        box_v = prior["box_v"] + dbox_v
        box_rel = is_push * torch.cat(
            (
                box_xy,
                torch.sin(box_yaw)[:, None],
                (torch.cos(box_yaw) - 1.0)[:, None],
                box_v,
            ),
            dim=-1,
        )
        out = torch.cat(
            (
                q_next,
                qd_next,
                twist_next,
                hands_next,
                prior["goal"],
                prior["obs"],
                box_rel,
                com_next,
                prior["flags"],
                prior["obs2"],
                prior["oh_xy"],
                prior["oh_rot"],
                prior["oh_z_ref"],
                head_drop_next,
                prior["is_gauntlet"],
            ),
            dim=-1,
        )
        return out.clamp(-6.0, 6.0)

    def step_ensemble(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        act = action.clamp(-1.0, 1.0)
        prior = self.analytical_prior(obs, act)
        inp = torch.cat((obs, act), dim=-1)
        d1 = self.dyn_1(inp)
        d2 = self.dyn_2(inp)
        s1 = self.compose(prior, d1)
        s2 = self.compose(prior, d2)
        s_mean = self.compose(prior, 0.5 * (d1 + d2))
        base_rew = analytical_step_reward_torch(
            obs, act, s_mean, self.home_hands, prev_action=prev_action, prev2_action=prev2_action
        )
        rew_inp = torch.cat((obs, act, s_mean), dim=-1)
        rew_res = 0.30 * torch.tanh(self.reward_head(rew_inp).squeeze(-1))
        rew = base_rew + rew_res
        disagreement = (s1 - s2).norm(dim=-1)
        return s1, s2, s_mean, rew, disagreement


class TwinQCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = _ln_mlp(OBS_DIM + ACTION_DIM, 256, 128, 1)
        self.q2 = _ln_mlp(OBS_DIM + ACTION_DIM, 256, 128, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat((obs, action.clamp(-1.0, 1.0)), dim=-1)
        return self.q1(inp).squeeze(-1), self.q2(inp).squeeze(-1)

    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, action)
        return torch.minimum(q1, q2)


class PolicyPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _ln_mlp(OBS_DIM, 256, 128, ACTION_DIM * 2)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        return mean, log_std.clamp(-3.2, 0.2)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.tanh(mean)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log((1.0 - action.square()).clamp(min=1e-6))
        return action, log_prob.sum(dim=-1)


class MppiPlanner:
    """Batched C1 spline-interpolated MPPI over the learned world model and Twin-Q critic."""

    def __init__(
        self,
        world: PhysicsResidualWorldModel,
        critic: TwinQCritic,
        policy: PolicyPrior,
        num_envs: int,
        device: torch.device,
        *,
        horizon: int = 30,
        knots: int = 6,
        candidates: int = 128,
        iterations: int = 3,
        temperature: float = 0.15,
        prior_fraction: float = 0.25,
        uncertainty_weight: float = 0.06,
        safety_weight: float = 0.55,
        gamma: float = 0.98,
    ):
        self.world = world
        self.critic = critic
        self.policy = policy
        self.num_envs = num_envs
        self.device = device
        self.horizon = horizon
        self.knots = knots
        self.candidates = candidates
        self.iterations = iterations
        self.temperature = temperature
        self.prior_fraction = prior_fraction
        self.uncertainty_weight = uncertainty_weight
        self.safety_weight = safety_weight
        self.gamma = gamma
        self.mean_knots = torch.zeros((num_envs, knots, ACTION_DIM), device=device)
        self.std_knots = torch.full((num_envs, knots, ACTION_DIM), 0.35, device=device)
        self.prev_action = torch.zeros((num_envs, ACTION_DIM), device=device)
        self.prev2_action = torch.zeros((num_envs, ACTION_DIM), device=device)

    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self.mean_knots.zero_()
            self.std_knots.fill_(0.35)
            self.prev_action.zero_()
            self.prev2_action.zero_()
        else:
            self.mean_knots[mask] = 0.0
            self.std_knots[mask] = 0.35
            self.prev_action[mask] = 0.0
            self.prev2_action[mask] = 0.0

    def shift(self) -> None:
        if self.knots > 1 and self.horizon > 1:
            full_seq = interpolate_knots_torch(self.mean_knots, self.horizon)
            frac = (
                torch.linspace(0.0, 1.0, self.knots, device=self.device)
                + 1.0 / float(self.horizon)
            ).clamp(max=1.0)
            idx = (frac * float(self.horizon - 1)).round().long().clamp(max=self.horizon - 1)
            self.mean_knots = full_seq.index_select(1, idx)

    @torch.no_grad()
    def evaluate_sequences(
        self,
        obs: torch.Tensor,
        sequences: torch.Tensor,
        *,
        prev_action: torch.Tensor | None = None,
        prev2_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate candidate sequences [B, C, H, A] on the learned world model."""
        bsz, cand, horizon, _ = sequences.shape
        state = obs[:, None, :].expand(bsz, cand, OBS_DIM).reshape(bsz * cand, OBS_DIM)
        base_prev = self.prev_action if prev_action is None else prev_action
        base_prev2 = self.prev2_action if prev2_action is None else prev2_action
        u_prev = base_prev[:, None, :].expand(bsz, cand, ACTION_DIM).reshape(bsz * cand, ACTION_DIM)
        u_prev2 = base_prev2[:, None, :].expand(bsz, cand, ACTION_DIM).reshape(
            bsz * cand, ACTION_DIM
        )
        total = torch.zeros(bsz * cand, device=obs.device, dtype=obs.dtype)
        discount = 1.0
        for h in range(horizon):
            u = sequences[:, :, h, :].reshape(bsz * cand, ACTION_DIM)
            _, _, s_next, pred_r, disagreement = self.world.step_ensemble(
                state, u, prev_action=u_prev, prev2_action=u_prev2
            )
            step_val = pred_r - self.uncertainty_weight * disagreement
            if self.safety_weight > 0.0:
                step_val = step_val - self.safety_weight * safety_barrier_torch(
                    s_next, self.world.home_hands
                )
            total = total + discount * step_val
            state = s_next
            u_prev2 = u_prev
            u_prev = u
            discount *= self.gamma
        terminal_u = self.policy.act(state)
        alive = (state[:, 67] > 1e-6).float()
        total = total + discount * alive * self.critic.min_q(state, terminal_u)
        return total.view(bsz, cand)

    @torch.no_grad()
    def _prior_knots(self, obs: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return torch.empty((len(obs), 0, self.knots, ACTION_DIM), device=obs.device)
        knot_indices = (
            torch.linspace(0, self.horizon - 1, self.knots, device=obs.device).round().long()
        )
        knot_set = set(knot_indices.tolist())
        state = obs[:, None, :].expand(len(obs), count, OBS_DIM).reshape(-1, OBS_DIM)
        collected: list[torch.Tensor] = []
        for h in range(self.horizon):
            u, _ = self.policy.sample(state)
            if h in knot_set:
                collected.append(u.view(len(obs), count, ACTION_DIM))
            if h < self.horizon - 1:
                _, _, state, _, _ = self.world.step_ensemble(state, u)
        return torch.stack(collected, dim=2)

    @torch.no_grad()
    def plan(
        self,
        obs: torch.Tensor,
        *,
        prev_action: torch.Tensor | None = None,
        prev2_action: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        use_prior: bool = True,
        shift_after: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz = len(obs)
        if bsz != self.num_envs:
            raise ValueError(f"expected batch size {self.num_envs}, got {bsz}")
        num_prior = int(round(self.candidates * self.prior_fraction)) if use_prior else 0
        num_prior = min(max(0, num_prior), max(0, self.candidates - 1))
        prior_knots = self._prior_knots(obs, num_prior)

        knot_scale = torch.linspace(0.45, 1.15, self.knots, device=obs.device).view(
            1, 1, self.knots, 1
        )
        arm_scale = torch.where(
            obs[:, 66] >= 0.5, 1.0, torch.where(obs[:, 76] >= 0.5, 0.65, 0.40)
        ).view(bsz, 1, 1, 1)
        crouch_scale = torch.where(obs[:, 76] < 0.5, 0.25, 1.0).view(bsz, 1, 1)
        old_seq = interpolate_knots_torch(self.mean_knots.unsqueeze(1), self.horizon)
        old_return = self.evaluate_sequences(
            obs, old_seq, prev_action=prev_action, prev2_action=prev2_action
        ).squeeze(1)

        base_prev = self.prev_action if prev_action is None else prev_action
        prev_mean_knots = self.mean_knots.clone()
        std = self.std_knots.clamp(0.06, 0.55)
        for it in range(self.iterations):
            num_rand = self.candidates - 1 - num_prior
            if noise is not None and it == 0:
                eps = noise.clone()
            else:
                eps = torch.randn((bsz, num_rand, self.knots, ACTION_DIM), device=obs.device)
            eps[:, :, :, 3:9] = eps[:, :, :, 3:9] * arm_scale
            eps[:, :, :, 9] = eps[:, :, :, 9] * crouch_scale
            rand_knots = (self.mean_knots.unsqueeze(1) + std.unsqueeze(1) * knot_scale * eps).clamp(
                -1.0, 1.0
            )
            cand_knots = torch.cat((self.mean_knots.unsqueeze(1), prior_knots, rand_knots), dim=1)
            seq = interpolate_knots_torch(cand_knots, self.horizon)
            returns = self.evaluate_sequences(
                obs, seq, prev_action=prev_action, prev2_action=prev2_action
            )
            g_max = returns.amax(dim=1, keepdim=True)
            weights = torch.softmax((returns - g_max) / max(self.temperature, 1e-4), dim=1)
            w_exp = weights[:, :, None, None]
            mean_k = (w_exp * cand_knots).sum(dim=1).clamp(-1.0, 1.0)
            if self.knots >= 2:
                smoothed = mean_k.clone()
                smoothed[:, 0] = 0.30 * base_prev + 0.55 * mean_k[:, 0] + 0.15 * mean_k[:, 1]
                if self.knots >= 3:
                    smoothed[:, 1:-1] = (
                        0.12 * mean_k[:, :-2] + 0.76 * mean_k[:, 1:-1] + 0.12 * mean_k[:, 2:]
                    )
                mean_k = smoothed.clamp(-1.0, 1.0)
            self.mean_knots = (0.25 * prev_mean_knots + 0.75 * mean_k).clamp(-1.0, 1.0)
            prev_mean_knots = self.mean_knots.clone()
            var = (w_exp * (cand_knots - self.mean_knots.unsqueeze(1)).square()).sum(dim=1)
            std = var.sqrt().clamp(0.06, 0.50)

        self.std_knots = std
        new_seq = interpolate_knots_torch(self.mean_knots.unsqueeze(1), self.horizon)
        new_return = self.evaluate_sequences(
            obs, new_seq, prev_action=prev_action, prev2_action=prev2_action
        ).squeeze(1)
        action = self.mean_knots[:, 0, :].clone()
        if shift_after:
            self.prev2_action.copy_(self.prev_action)
            self.prev_action.copy_(action)
            self.shift()
        return action, {"old_return": old_return, "new_return": new_return}


class ReplayBuffer:
    """Contiguous GPU replay buffer preserving episode boundaries."""

    def __init__(self, capacity: int, num_envs: int, device: torch.device):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        self.obs = torch.empty((capacity, num_envs, OBS_DIM), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((capacity, num_envs, OBS_DIM), dtype=torch.float32,
                                    device=device)
        self.action = torch.empty((capacity, num_envs, ACTION_DIM), dtype=torch.float32,
                                  device=device)
        self.prev_action = torch.empty((capacity, num_envs, ACTION_DIM), dtype=torch.float32,
                                       device=device)
        self.prev2_action = torch.empty((capacity, num_envs, ACTION_DIM), dtype=torch.float32,
                                        device=device)
        self.plan_action = torch.empty((capacity, num_envs, ACTION_DIM), dtype=torch.float32,
                                       device=device)
        self.reward = torch.empty((capacity, num_envs), dtype=torch.float32, device=device)
        self.done = torch.empty((capacity, num_envs), dtype=torch.bool, device=device)
        self.episode_id = torch.empty((capacity, num_envs), dtype=torch.int64, device=device)
        self.cursor = 0
        self.size = 0

    def add(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        prev2_action: torch.Tensor,
        plan_action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        episode_id: torch.Tensor,
    ) -> None:
        self.obs[self.cursor].copy_(obs)
        self.next_obs[self.cursor].copy_(next_obs)
        self.action[self.cursor].copy_(action)
        self.prev_action[self.cursor].copy_(prev_action)
        self.prev2_action[self.cursor].copy_(prev2_action)
        self.plan_action[self.cursor].copy_(plan_action)
        self.reward[self.cursor].copy_(reward)
        self.done[self.cursor].copy_(done)
        self.episode_id[self.cursor].copy_(episode_id)
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, horizon: int, batch_size: int) -> dict[str, torch.Tensor]:
        if self.size < horizon:
            raise ValueError("insufficient transitions in replay buffer")
        oldest = self.cursor - self.size
        starts = torch.randint(0, self.size - horizon + 1, (batch_size,), device=self.device)
        offsets = torch.arange(horizon, device=self.device)[:, None]
        times = (oldest + starts + offsets) % self.capacity
        envs = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        return {
            "obs": self.obs[times, envs],
            "next_obs": self.next_obs[times, envs],
            "action": self.action[times, envs],
            "prev_action": self.prev_action[times, envs],
            "prev2_action": self.prev2_action[times, envs],
            "plan_action": self.plan_action[times, envs],
            "reward": self.reward[times, envs],
            "done": self.done[times, envs],
            "episode_id": self.episode_id[times, envs],
        }


def _warmup_guide_action(obs: torch.Tensor, home_hands: torch.Tensor) -> torch.Tensor:
    """Ego-centric 3D slalom + overhead crouch teacher used strictly during replay warmup."""
    base_u = reactive_wbc_action(obs, home_hands)
    is_g = (obs[:, 76] >= 0.5) & (obs[:, 66] < 0.5)
    if not bool(is_g.any()):
        return base_u
    g_rel = obs[:, 53:56]
    o1 = obs[:, 56:58]
    o2 = obs[:, 68:70]
    oh_x = obs[:, 70]
    tri = (o2[:, 0] - o1[:, 0]) * (g_rel[:, 1] - o1[:, 1]) - (o2[:, 1] - o1[:, 1]) * (
        g_rel[:, 0] - o1[:, 0]
    )
    side_g1 = torch.where(tri >= 0.0, -1.0, 1.0)
    y1_tgt = o1[:, 1] + side_g1 * 0.48
    y2_tgt = o2[:, 1] - side_g1 * 0.50
    pass_1 = o1[:, 0] < -0.18
    pass_2 = o2[:, 0] < -0.18
    ty = torch.where(~pass_1, y1_tgt, torch.where(~pass_2, y2_tgt, g_rel[:, 1]))
    near_o2 = pass_1 & (~pass_2) & (o2[:, 0] > 0.10) & (o2[:, 0] < 0.78)
    near_o1 = (~pass_1) & (o1[:, 0] > 0.10) & (o1[:, 0] < 0.72)
    brake = torch.where(
        near_o1 | near_o2,
        (1.0 - 0.90 * (ty.abs() / 0.28).clamp(0.0, 1.0)).clamp(min=0.08),
        1.0,
    )
    g_u = torch.zeros_like(base_u)
    g_u[:, 0] = (g_rel[:, 0] * 4.5).clamp(-1.0, 1.0) * brake
    g_u[:, 1] = (ty * 4.8).clamp(-1.0, 1.0)
    g_u[:, 2] = (g_rel[:, 2] * 2.5).clamp(-1.0, 1.0)
    g_u[:, 3:9] = g_u.new_tensor([-0.92, -0.45, 0.15, -0.92, 0.45, 0.15])
    need_duck = (oh_x > -0.28) & (oh_x < 0.62)
    g_u[:, 9] = torch.where(need_duck, 0.95, 0.0)
    return torch.where(is_g[:, None], g_u, base_u).clamp(-1.0, 1.0)


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.lerp_(sp, tau)


def export_tdmpc(
    path: Path,
    world: PhysicsResidualWorldModel,
    critic: TwinQCritic,
    policy: PolicyPrior,
    robot: LunaModel,
    sim_steps: int,
) -> None:
    payload: dict[str, np.ndarray | str | int | tuple[str, ...]] = {
        "format": TDMPC_FORMAT,
        "urdf_sha256": robot.fingerprint,
        "joints": JOINTS,
        "dt": np.float32(DT),
        "episode": np.int64(EPISODE),
        "sim_steps": np.int64(sim_steps),
        "home": HOME.astype(np.float32),
        "home_hands": world.home_hands.detach().cpu().numpy().astype(np.float32),
    }
    for prefix, module in (("world", world), ("critic", critic), ("policy", policy)):
        for key, tensor in module.state_dict().items():
            payload[f"{prefix}.{key}"] = tensor.detach().cpu().numpy()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    os.replace(tmp, path)


def load_tdmpc_torch(
    path: Path, robot: LunaModel, device: torch.device
) -> tuple[PhysicsResidualWorldModel, TwinQCritic, PolicyPrior, int]:
    world = PhysicsResidualWorldModel(robot).to(device)
    critic = TwinQCritic().to(device)
    policy = PolicyPrior().to(device)
    with np.load(path, allow_pickle=False) as data:
        if data["format"].item() != TDMPC_FORMAT or data["urdf_sha256"].item() != robot.fingerprint:
            raise ValueError("TD-MPC checkpoint format or URDF fingerprint mismatch")
        for prefix, module in (("world", world), ("critic", critic), ("policy", policy)):
            state = {
                k: torch.as_tensor(data[f"{prefix}.{k}"], device=device)
                for k in module.state_dict()
            }
            module.load_state_dict(state)
        sim_steps = int(data["sim_steps"])
    return world, critic, policy, sim_steps


class TdMpcLearner:
    """Online TD-MPC2 trainer on MuJoCo Warp (or CPU fallback)."""

    def __init__(
        self,
        env: WarpLunaMbrlEnv | CpuLunaMbrlEnv,
        robot: LunaModel,
        device: torch.device,
        *,
        horizon_train: int = 6,
        gamma: float = 0.98,
        batch_size: int = 512,
        updates_per_round: int = 5,
        mppi_candidates: int = 64,
        mppi_horizon: int = 28,
        mppi_knots: int = 6,
        mppi_iterations: int = 2,
        mppi_temperature: float = 0.15,
    ):
        self.env = env
        self.robot = robot
        self.device = device
        self.horizon_train = horizon_train
        self.gamma = gamma
        self.batch_size = batch_size
        self.updates_per_round = updates_per_round
        self.ret_scale = 1.0

        self.world = PhysicsResidualWorldModel(robot).to(device)
        self.critic = TwinQCritic().to(device)
        self.target_critic = TwinQCritic().to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.requires_grad_(False)
        self.policy = PolicyPrior().to(device)

        fused = device.type == "cuda"
        self.world_opt = torch.optim.Adam(self.world.parameters(), lr=3e-4, fused=fused)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4, fused=fused)
        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=2e-4, fused=fused)

        self.planner = MppiPlanner(
            self.world,
            self.critic,
            self.policy,
            env.count,
            device,
            horizon=mppi_horizon,
            knots=mppi_knots,
            candidates=mppi_candidates,
            iterations=mppi_iterations,
            temperature=mppi_temperature,
            gamma=gamma,
        )
        self.replay = ReplayBuffer(2048, env.count, device)
        self.episode_id = torch.zeros(env.count, dtype=torch.int64, device=device)
        self.sim_steps = 0
        self.obs = self.env.reset(self.env.sample_split(0), randomize=True)
        self.exec_prev_action = torch.zeros((env.count, ACTION_DIM), device=device)
        self.exec_prev2_action = torch.zeros((env.count, ACTION_DIM), device=device)
        self.planner.reset()

    def warmup(self, steps: int = 300) -> None:
        guided = int(round(self.env.count * 0.65))
        knots = torch.empty((self.env.count - guided, 5, ACTION_DIM), device=self.device).uniform_(
            -1.0, 1.0
        )
        smooth_seq = interpolate_knots_torch(knots, max(steps, 12))
        for t in range(steps):
            with torch.no_grad():
                clean_wbc = _warmup_guide_action(self.obs[:guided], self.env.home_hands)
                wbc_a = (clean_wbc + 0.15 * torch.randn_like(clean_wbc)).clamp(-1.0, 1.0)
                rand_a = smooth_seq[:, t % smooth_seq.shape[1]]
                action = torch.cat((wbc_a, rand_a), dim=0)
                plan_action = torch.cat((clean_wbc, rand_a), dim=0)
            prev_act = self.exec_prev_action.clone()
            prev2_act = self.exec_prev2_action.clone()
            next_obs, reward, done, _ = self.env.step(action)
            self.replay.add(
                self.obs,
                next_obs,
                action,
                prev_act,
                prev2_act,
                plan_action,
                reward,
                done,
                self.episode_id,
            )
            self.exec_prev2_action = torch.where(done[:, None], 0.0, prev_act)
            self.exec_prev_action = torch.where(done[:, None], 0.0, action)
            self.sim_steps += self.env.count
            if bool(done.any()):
                self.episode_id[done] += 1
                next_obs = self.env.reset_where(done, self.env.sample_split(0), randomize=True)
                self.planner.reset(done)
            self.obs = next_obs
        for _ in range(20):
            self.update()

    def collect(self, steps: int, noise_std: float) -> dict[str, float]:
        rewards: list[torch.Tensor] = []
        successes: list[float] = []
        collisions: list[float] = []
        for _ in range(steps):
            with torch.no_grad():
                prev_act = self.exec_prev_action.clone()
                prev2_act = self.exec_prev2_action.clone()
                plan_act, _ = self.planner.plan(
                    self.obs, prev_action=prev_act, prev2_action=prev2_act
                )
                action = plan_act
                if noise_std > 0.0:
                    action = (plan_act + noise_std * torch.randn_like(plan_act)).clamp(-1.0, 1.0)
            next_obs, reward, done, info = self.env.step(action)
            self.replay.add(
                self.obs,
                next_obs,
                action,
                prev_act,
                prev2_act,
                plan_act,
                reward,
                done,
                self.episode_id,
            )
            self.exec_prev2_action = torch.where(done[:, None], 0.0, prev_act)
            self.exec_prev_action = torch.where(done[:, None], 0.0, action)
            self.sim_steps += self.env.count
            rewards.append(reward.mean())
            if bool(done.any()):
                successes.append(float(info["success"][done].float().mean()))
                collisions.append(float(info["ever_collided"][done].float().mean()))
                self.episode_id[done] += 1
                next_obs = self.env.reset_where(done, self.env.sample_split(0), randomize=True)
                self.planner.reset(done)
            self.obs = next_obs
        stats = {"collect_reward": float(torch.stack(rewards).mean())}
        if successes:
            stats["train_success"] = float(np.mean(successes))
            stats["train_collision"] = float(np.mean(collisions))
        return stats

    def update(self) -> dict[str, float]:
        w_losses, c_losses, p_losses = [], [], []
        smooth_l1 = nn.SmoothL1Loss(beta=1.0, reduction="none")
        for _ in range(self.updates_per_round):
            batch = self.replay.sample(self.horizon_train, self.batch_size)
            obs_seq = batch["obs"]
            next_seq = batch["next_obs"]
            act_seq = batch["action"]
            prev_act0 = batch["prev_action"][0]
            prev2_act0 = batch["prev2_action"][0]
            rew_seq = batch["reward"]
            done_seq = batch["done"]
            valid_seq = batch["episode_id"] == batch["episode_id"][0:1]

            # 1. World model + reward residual loss over horizon_train steps
            state = obs_seq[0]
            world_loss = state.new_zeros(())
            for h in range(self.horizon_train):
                p_act_h = prev_act0 if h == 0 else act_seq[h - 1]
                p2_act_h = (
                    prev2_act0
                    if h == 0
                    else (prev_act0 if h == 1 else act_seq[h - 2])
                )
                s1, s2, s_mean, rew_pred, _ = self.world.step_ensemble(
                    state, act_seq[h], prev_action=p_act_h, prev2_action=p2_act_h
                )
                mask = valid_seq[h].float()
                denom = mask.sum().clamp(min=1.0)
                w = self.world.obs_weights
                err1 = ((s1 - next_seq[h]).square() * w).mean(dim=-1)
                err2 = ((s2 - next_seq[h]).square() * w).mean(dim=-1)
                r_err = (rew_pred - rew_seq[h]).square()
                step_loss = (err1 + err2 + 0.5 * r_err) * mask
                world_loss = world_loss + (0.9 ** h) * step_loss.sum() / denom
                state = s_mean

            self.world_opt.zero_grad(set_to_none=True)
            world_loss.backward()
            nn.utils.clip_grad_norm_(self.world.parameters(), 1.0)
            self.world_opt.step()

            # 2. Twin-Q critic loss with target-policy smoothing & finite-horizon clamping
            critic_loss = state.new_zeros(())
            for h in range(self.horizon_train):
                mask = valid_seq[h].float()
                denom = mask.sum().clamp(min=1.0)
                with torch.no_grad():
                    a_det = self.policy.act(next_seq[h])
                    a_smp, _ = self.policy.sample(next_seq[h])
                    a_next = (0.75 * a_det + 0.25 * a_smp).clamp(-1.0, 1.0)
                    q_next = self.target_critic.min_q(next_seq[h], a_next)
                    not_done = (~done_seq[h]).float()
                    td_target = (rew_seq[h] + not_done * self.gamma * q_next).clamp(-250.0, 450.0)
                q1, q2 = self.critic(obs_seq[h], act_seq[h])
                c_step = (smooth_l1(q1, td_target) + smooth_l1(q2, td_target)) * mask
                critic_loss = critic_loss + (0.9 ** h) * c_step.sum() / denom

            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_opt.step()
            _soft_update(self.target_critic, self.critic, tau=0.01)

            # 3. Policy prior with TD-MPC2 percentile return scaling + smooth MPPI distillation
            self.world.requires_grad_(False)
            self.critic.requires_grad_(False)
            s0 = obs_seq[0]
            mean0, _ = self.policy(s0)
            a0, logp0 = self.policy.sample(s0)
            q_val = self.critic.min_q(s0, a0)

            imag_state = s0
            imag_ret = s0.new_zeros(len(s0))
            prev_imag_a = prev_act0
            prev2_imag_a = prev2_act0
            discount = 1.0
            for _ in range(4):
                ah, _ = self.policy.sample(imag_state)
                _, _, imag_state, pred_r, disagree_h = self.world.step_ensemble(
                    imag_state, ah, prev_action=prev_imag_a, prev2_action=prev2_imag_a
                )
                step_val = (
                    pred_r
                    - 0.06 * disagree_h
                    - 0.55 * safety_barrier_torch(imag_state, self.world.home_hands)
                )
                imag_ret = imag_ret + discount * step_val
                prev2_imag_a = prev_imag_a
                prev_imag_a = ah
                discount *= self.gamma
            a_end, _ = self.policy.sample(imag_state)
            alive_end = (imag_state[:, 67] > 1e-6).float()
            imag_ret = imag_ret + discount * alive_end * self.critic.min_q(imag_state, a_end)
            raw_obj = 0.45 * q_val + 0.55 * imag_ret
            with torch.no_grad():
                p05 = torch.quantile(raw_obj.detach(), 0.05)
                p95 = torch.quantile(raw_obj.detach(), 0.95)
                span = float((p95 - p05).clamp(min=1.0))
                self.ret_scale = 0.95 * self.ret_scale + 0.05 * span
            bc_loss = (torch.tanh(mean0) - batch["plan_action"][0]).square().mean()
            slew_bc = (torch.tanh(mean0) - prev_act0).square().mean()
            policy_loss = (
                -0.45 * (raw_obj / self.ret_scale - 0.003 * logp0).mean()
                + 2.50 * bc_loss
                + 0.08 * slew_bc
            )

            self.policy_opt.zero_grad(set_to_none=True)
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.policy_opt.step()
            self.world.requires_grad_(True)
            self.critic.requires_grad_(True)

            w_losses.append(world_loss.detach())
            c_losses.append(critic_loss.detach())
            p_losses.append(policy_loss.detach())

        return {
            "world_loss": float(torch.stack(w_losses).mean()),
            "critic_loss": float(torch.stack(c_losses).mean()),
            "policy_loss": float(torch.stack(p_losses).mean()),
        }


@torch.no_grad()
def validate_tdmpc(
    eval_env: WarpLunaMbrlEnv | CpuLunaMbrlEnv,
    world: PhysicsResidualWorldModel,
    critic: TwinQCritic,
    policy: PolicyPrior,
    split: int = 1,
    *,
    candidates: int = 128,
    use_mppi: bool = True,
) -> dict[str, float]:
    indices = torch.as_tensor(eval_env.split_indices(split), dtype=torch.long,
                              device=eval_env.device)
    if len(indices) != eval_env.count:
        raise ValueError(
            f"eval_env.count ({eval_env.count}) must match split size ({len(indices)})"
        )
    obs = eval_env.reset(indices)
    planner = MppiPlanner(
        world, critic, policy, len(indices), eval_env.device,
        horizon=30, knots=6, candidates=candidates, iterations=3, temperature=0.15,
    )
    total_ret = torch.zeros(len(indices), device=eval_env.device)
    for _ in range(EPISODE):
        action = planner.plan(obs)[0] if use_mppi else policy.act(obs)
        obs, reward, _, info = eval_env.step(action)
        total_ret += reward
    push = info["is_push"] > 0.5
    gaunt = (info["is_gauntlet"] > 0.5) & (~push)
    nav = (~push) & (~gaunt)
    return {
        "success_pct": float(100.0 * info["success"].float().mean()),
        "gauntlet_success_pct": float(100.0 * info["success"][gaunt].float().mean())
        if bool(gaunt.any()) else 0.0,
        "nav_success_pct": float(100.0 * info["success"][nav].float().mean())
        if bool(nav.any()) else 0.0,
        "push_success_pct": float(100.0 * info["success"][push].float().mean())
        if bool(push.any()) else 0.0,
        "collision_pct": float(100.0 * info["ever_collided"].float().mean()),
        "mean_return": float(total_ret.mean()),
        "score": float(info["success"].float().mean() - 0.25 * info["ever_collided"].float().mean()
                       + 0.001 * total_ret.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--run", type=Path, default=Path("outputs/luna_mbrl_tdmpc"))
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--collect-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--seed", type=int, default=680)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".train.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another trainer owns this run directory")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    robot = LunaModel(args.urdf)
    scenarios = make_scenarios(seed=args.seed)
    train_env = WarpLunaMbrlEnv(robot, scenarios, args.num_envs, device)
    val_count = len(train_env.split_indices(1))
    val_env = WarpLunaMbrlEnv(robot, scenarios, val_count, device)

    config = {
        "format": TDMPC_FORMAT,
        "urdf": robot.fingerprint,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "collect_steps": args.collect_steps,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "episode": EPISODE,
        "dt": DT,
        "milestones": list(MILESTONES),
    }
    atomic_json(run / "config.json", config)

    learner = TdMpcLearner(train_env, robot, device)
    stopping = False

    def handle_sig(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    learner.warmup(args.warmup)
    started = time.monotonic()
    saved_milestones: set[int] = set()
    best_val = -math.inf
    best_file: Path | None = None
    completed = 0

    def record(state: str, stats: dict | None = None):
        elapsed = (time.monotonic() - started) / max(1, completed)
        payload = {
            "state": state,
            "pid": os.getpid(),
            "iteration": completed,
            "target": args.iterations,
            "sim_steps": learner.sim_steps,
            "secs_per_iteration": elapsed,
            **(stats or {}),
        }
        atomic_json(run / "status.json", payload)
        print(json.dumps(payload), flush=True)

    try:
        for index in range(args.iterations):
            if stopping:
                break
            frac = index / max(1, args.iterations)
            noise_std = 0.22 - 0.16 * frac
            c_stats = learner.collect(args.collect_steps, noise_std)
            u_stats = learner.update()
            completed = index + 1
            if not all(np.isfinite(v) for v in u_stats.values()):
                raise FloatingPointError(f"non-finite TD-MPC loss at {completed}: {u_stats}")

            for milestone in MILESTONES:
                if milestone not in saved_milestones and (
                    learner.sim_steps >= milestone or completed == args.iterations
                ):
                    saved_milestones.add(milestone)
                    m_path = run / f"tdmpc_step_{milestone // 1000:04d}k.npz"
                    export_tdmpc(
                        m_path, learner.world, learner.critic, learner.policy,
                        robot, learner.sim_steps,
                    )
                    val_stats = validate_tdmpc(
                        val_env, learner.world, learner.critic, learner.policy, split=1
                    )
                    record("milestone", {"milestone": milestone, **val_stats})
                    if val_stats["score"] > best_val:
                        best_val = val_stats["score"]
                        best_file = m_path

            if completed == 1 or completed % args.log_every == 0:
                record("training", {**c_stats, **u_stats})
    except Exception as error:
        record("failed", {"error": str(error)})
        raise

    final_path = run / "tdmpc_final.npz"
    export_tdmpc(
        final_path, learner.world, learner.critic, learner.policy, robot, learner.sim_steps
    )
    if best_file is None:
        best_file = final_path
    tmp_best = run / "best_tdmpc.tmp"
    shutil.copyfile(best_file, tmp_best)
    os.replace(tmp_best, run / "best_tdmpc.npz")
    state_label = "complete" if completed == args.iterations else "interrupted"
    record(state_label, {"best_file": best_file.name})


if __name__ == "__main__":
    main()
