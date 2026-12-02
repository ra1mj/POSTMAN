"""Native mjlab ActionTerm for Luna 680 25-DoF coupled whole-body control."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from postman.asset_zoo.robots.luna_680 import HEAD_RADIUS, LUNA_BASE_JOINTS
from postman.luna.model import DT, HOME, JOINTS, LunaModel, default_urdf

from .industrial_scene import BASE_STOP_X, CORRIDOR_HALF_Y
from .kinematics_torch import BatchedLunaKinematics

BASE_ACCEL = (0.42, 0.38, 0.65)
BASE_JERK = (2.2, 2.0, 3.2)
COM_WBC_GAIN = 2.8
JOINT_SMOOTH_ALPHA = 0.72
MAX_CROUCH_ACC = 3.5
MAX_CROUCH_VEL = 1.1
OMEGA_BASE = 6.5
OMEGA_CROUCH = 6.5
IND_ROT_GAIN = 1.6
IND_DAMPING = 0.0144
IND_POS_MARGIN = 0.015

IND_MAX_CROUCH = 0.76
IND_ACTION_DIM = 10
IND_BASE_RATE = (0.46, 0.38, 0.72)
IND_HAND_OFFSET = (0.40, 0.38, 0.22)
IND_LEAD_TIME = 0.15
IND_XYZ_GAIN = 7.2
IND_ROT_WEIGHT = 0.04
IND_COM_WEIGHT = 0.08
IND_JOINT_RATE = (0.24, 0.80, 1.60, 0.80, 0.24, 0.30, *[1.55] * 14, 0.50, 0.50)


def _anisotropic_angle_error(goal: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    relative = goal @ actual.transpose(-1, -2)
    return 0.5 * torch.stack(
        (
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ),
        dim=-1,
    )


def _all_env_ids(env, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    return env_ids.to(device=env.device, dtype=torch.long)


@dataclass(kw_only=True)
class LunaIndustrialWbcActionCfg(ActionTermCfg):
    """Configuration for 10-D task-space -> 25-DoF coupled Luna 680 WBC action."""

    prior_scale: float = 1.0
    residual_scale: float = 1.0
    min_hand_z: float = 0.895

    def build(self, env) -> LunaIndustrialWbcAction:
        return LunaIndustrialWbcAction(self, env)


class LunaIndustrialWbcAction(ActionTerm):
    """Coupled 25-DoF damped-least-squares WBC, sagittal crouch, and jerk-limited filter."""

    def __init__(self, cfg: LunaIndustrialWbcActionCfg, env):
        super().__init__(cfg, env)
        robot = env.scene[cfg.entity_name]
        names = tuple(robot.joint_names)
        self._base_ids = torch.tensor(
            [names.index(n) for n in LUNA_BASE_JOINTS], device=self.device, dtype=torch.long
        )
        self._joint_ids = torch.tensor(
            [names.index(n) for n in JOINTS], device=self.device, dtype=torch.long
        )
        self._kin = BatchedLunaKinematics(device=self.device, dtype=torch.float32)

        luna = LunaModel(default_urdf(), meshes=False)
        self._home_q = torch.tensor(HOME, device=self.device, dtype=torch.float32)
        home_fk = self._kin.forward(self._home_q[None])
        self._home_hands = home_fk["hands_body"][0].detach()
        self._home_rots = home_fk["rots_body"][0].detach()
        self._home_com_xy = home_fk["com_body_xy"][0].detach()
        del luna

        self._base_rate = torch.tensor(IND_BASE_RATE, device=self.device, dtype=torch.float32)
        self._base_accel = (
            torch.tensor(BASE_ACCEL, device=self.device, dtype=torch.float32) * 1.75
        )
        self._base_jerk = torch.tensor(BASE_JERK, device=self.device, dtype=torch.float32) * 2.0
        self._joint_rate = torch.tensor(IND_JOINT_RATE, device=self.device, dtype=torch.float32)
        self._hand_offset = torch.tensor(IND_HAND_OFFSET, device=self.device, dtype=torch.float32)
        self._ws_bias = torch.tensor(
            [0.0, 0.0, 0.0, 0.05, -0.21, 0.18, 0.05, 0.21, 0.18],
            device=self.device,
            dtype=torch.float32,
        )[None]

        base_assist = torch.tensor([0.04, 0.04, 0.04], device=self.device, dtype=torch.float32)
        waist_freedom = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.02], device=self.device, dtype=torch.float32
        )
        arm_freedom = torch.ones(14, device=self.device, dtype=torch.float32)
        head_freedom = torch.zeros(2, device=self.device, dtype=torch.float32)
        self._freedom_ext = torch.cat((base_assist, waist_freedom, arm_freedom, head_freedom))[
            None, :, None
        ]

        self._weights_ext = torch.tensor(
            [1.0, 1.0, 1.0, *[IND_ROT_WEIGHT] * 3] * 2 + [IND_COM_WEIGHT, IND_COM_WEIGHT],
            device=self.device,
            dtype=torch.float32,
        )
        self._reg_ext = torch.eye(14, device=self.device, dtype=torch.float32) * (
            IND_DAMPING**2
        )

        bsz = self.num_envs
        with torch.inference_mode(False):
            self._raw_actions = torch.zeros((bsz, IND_ACTION_DIM), device=self.device)
            self._prev_q_cmd = self._home_q[None].expand(bsz, -1).clone()
            self._prev_base_cmd = torch.zeros((bsz, 3), device=self.device)
            self._prev_base_acc = torch.zeros((bsz, 3), device=self.device)
            self._prev_crouch = torch.zeros(bsz, device=self.device)
            self._prev_crouch_vel = torch.zeros(bsz, device=self.device)
            self._applied_base_vel_w = torch.zeros((bsz, 3), device=self.device)
            self._applied_q_cmd = self._prev_q_cmd.clone()
        self.latest_fk: dict[str, torch.Tensor] = self._kin.forward(self._prev_q_cmd)

    @property
    def action_dim(self) -> int:
        return IND_ACTION_DIM

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def base_cmd_body(self) -> torch.Tensor:
        return self._prev_base_cmd

    @property
    def crouch(self) -> torch.Tensor:
        return self._prev_crouch

    @property
    def home_hands(self) -> torch.Tensor:
        return self._home_hands

    @property
    def home_com_xy(self) -> torch.Tensor:
        return self._home_com_xy

    @property
    def base_rate(self) -> torch.Tensor:
        return self._base_rate

    def _nominal_guide(self, head_top_z: torch.Tensor) -> torch.Tensor:
        """SE(2) active-bollard slalom & plateau gantry guide (center-only table approach)."""
        state = getattr(self._env, "_industrial_state", None)
        if state is None:
            return torch.zeros((self.num_envs, IND_ACTION_DIM), device=self.device)

        robot = self._env.scene[self.cfg.entity_name]
        bpose = robot.data.joint_pos[:, self._base_ids]
        bx, by, byaw = bpose[:, 0], bpose[:, 1], bpose[:, 2]
        bxy = bpose[:, :2]

        # Nominal guide heads to workstation center [3.05, 0.0] (RL handles off-axis tote/goal)
        stand_xy = torch.stack((torch.full_like(bx, 3.05), torch.zeros_like(by)), dim=-1)
        to_stand_w = stand_xy - bxy

        # Single active upcoming bollard selector with latched per-episode pass side
        o1 = state["obs1_xy"]
        o2 = state["obs2_xy"]
        av1 = state["avoid1_y"]
        av2 = state["avoid2_y"]
        use_1 = bx < (o1[:, 0] + 0.22)
        use_2 = (~use_1) & (bx < (o2[:, 0] + 0.24))
        active = use_1 | use_2
        ox = torch.where(use_1, o1[:, 0], o2[:, 0])
        oy = torch.where(use_1, o1[:, 1], o2[:, 1])
        avy = torch.where(use_1, av1, av2)
        dx = ox - bx
        y_err_av = avy - by
        vy_w = torch.where(
            active,
            (y_err_av * 1.75).clamp(-0.38, 0.38),
            (to_stand_w[:, 1] * 1.0).clamp(-0.35, 0.35),
        )

        chicane_prep = use_1 & (bx > o1[:, 0] - 0.10) & ((av2 - by).abs() > 0.34)
        need_lane = active & (dx < 0.82) & (dx > -0.22) & ((by - oy).abs() < 0.50)
        lane_factor = (1.0 - (y_err_av.abs() - 0.05) / 0.11).clamp(0.0, 1.0)
        vx_nom = (to_stand_w[:, 0] * 0.85).clamp(-0.15, 0.45)
        vx_w = torch.where(chicane_prep, vx_nom * 0.22, vx_nom)
        vx_w = torch.where(need_lane, torch.minimum(vx_w, 0.45 * lane_factor), vx_w)

        oh_x = state["oh_pose"][:, 0]
        oh_z = state["oh_pose"][:, 3]
        crouch = ((bx - (oh_x - 1.18)) / 0.22).clamp(0.0, 1.0) * (
            ((oh_x + 0.22) - bx) / 0.10
        ).clamp(0.0, 1.0)
        gantry_wait = (bx > oh_x - 0.65) & (bx < oh_x + 0.24) & (head_top_z > oh_z - 0.015)
        standup_wait = (bx > oh_x + 0.20) & (bx < oh_x + 0.36) & (self._prev_crouch > 0.08)
        vx_w = torch.where(gantry_wait | standup_wait, torch.zeros_like(vx_w), vx_w)

        c, s = torch.cos(byaw), torch.sin(byaw)
        vx_b = ((c * vx_w + s * vy_w) / self._base_rate[0]).clamp(-1.0, 1.0)
        vy_b = ((-s * vx_w + c * vy_w) / self._base_rate[1]).clamp(-1.0, 1.0)

        yaw_err = torch.remainder(0.0 - byaw + torch.pi, 2.0 * torch.pi) - torch.pi
        wz = ((1.6 * yaw_err) / self._base_rate[2]).clamp(-1.0, 1.0)

        tuck = (bx < oh_x + 0.20).float()
        reach = ((bx - (oh_x + 0.20)) / 0.14).clamp(0.0, 1.0)
        dx_hand = -0.58 * tuck + 0.05 * reach
        dy_left = -0.32 * tuck
        dy_right = 0.32 * tuck
        dz_hand = 0.48 * reach

        return torch.stack(
            (
                vx_b,
                vy_b,
                wz,
                dx_hand,
                dy_left,
                dz_hand,
                dx_hand,
                dy_right,
                dz_hand,
                crouch,
            ),
            dim=-1,
        )

    def _decode_wbc(self, u: torch.Tensor, q: torch.Tensor, fk: dict[str, torch.Tensor]) -> None:
        bsz = q.shape[0]
        hands_body = fk["hands_body"]
        rots_body = fk["rots_body"]
        axes_body = fk["axes_body"]
        anchors_body = fk["anchors_body"]
        com_body_xy = fk["com_body_xy"]
        sub_com_body = fk["sub_com_body"]

        # 2nd-order critically damped waist pantograph crouch
        u_crouch = u[:, 9].clamp(0.0, 1.0)
        acc_c = (
            (OMEGA_CROUCH**2) * (u_crouch - self._prev_crouch)
            - 2.0 * OMEGA_CROUCH * self._prev_crouch_vel
        ).clamp(-MAX_CROUCH_ACC, MAX_CROUCH_ACC)
        crouch_vel = (self._prev_crouch_vel + DT * acc_c).clamp(-MAX_CROUCH_VEL, MAX_CROUCH_VEL)
        crouch_raw = self._prev_crouch + DT * crouch_vel
        crouch = crouch_raw.clamp(0.0, 1.0)
        hit_c = ((crouch_raw <= 0.0) & (crouch_vel < 0.0)) | (
            (crouch_raw >= 1.0) & (crouch_vel > 0.0)
        )
        crouch_vel = torch.where(hit_c, 0.0, crouch_vel)

        alpha = IND_MAX_CROUCH * crouch
        torso_drop = 0.215 * alpha + 0.198 * alpha.square()

        # Coupled task-space wrist targets with self-collision + tabletop height protection
        goal_offset = u[:, 3:9].reshape(bsz, 2, 3) * self._hand_offset[None, None]
        goal_hands = self._home_hands[None] + goal_offset
        sep_y = goal_hands[:, 0, 1] - goal_hands[:, 1, 1]
        def_y = torch.relu(0.16 - sep_y)
        gx_c = goal_hands[:, :, 0].clamp(min=0.18)
        gy_c = torch.stack(
            (goal_hands[:, 0, 1] + 0.5 * def_y, goal_hands[:, 1, 1] - 0.5 * def_y), dim=-1
        )
        gz_c = (goal_hands[:, :, 2] - torso_drop[:, None]).clamp(
            min=float(self.cfg.min_hand_z) * (1.0 - 0.35 * crouch[:, None])
        )
        goal_hands = torch.stack((gx_c, gy_c, gz_c), dim=-1)

        mean_off_x = 0.5 * (goal_offset[:, 0, 0] + goal_offset[:, 1, 0])
        mean_off_y = 0.5 * (goal_offset[:, 0, 1] + goal_offset[:, 1, 1])
        reach_mag = torch.hypot(
            torch.relu(mean_off_x - 0.04),
            torch.relu(mean_off_y.abs() - 0.04) * (mean_off_x > -0.02).float(),
        )
        assist_gate = (reach_mag / 0.08).clamp(0.0, 1.0)

        xyz_err = goal_hands - hands_body
        rpy_err = _anisotropic_angle_error(self._home_rots[None], rots_body)
        hand_vel = torch.cat(
            (IND_XYZ_GAIN * xyz_err, IND_ROT_GAIN * rpy_err), dim=-1
        ).reshape(bsz, 12)
        com_vel = -COM_WBC_GAIN * (com_body_xy - self._home_com_xy[None])
        task_vel = torch.cat((hand_vel, com_vel), dim=-1) * self._weights_ext[None]

        direction = hands_body[:, :, None] - anchors_body[:, None]
        jac_pos = torch.linalg.cross(axes_body[:, None].expand_as(direction), direction)
        jac_rot = axes_body[:, None].expand_as(jac_pos)
        jac_joints = (
            (torch.cat((jac_pos, jac_rot), dim=-1) * self._kin.chain)
            .transpose(-1, -2)
            .reshape(bsz, 12, 22)
        )

        px, py = hands_body[:, :, 0], hands_body[:, :, 1]
        zeros, ones = torch.zeros_like(px), torch.ones_like(px)
        jac_base = (
            torch.stack(
                (
                    torch.stack(
                        (
                            torch.stack((ones[:, 0], zeros[:, 0], -py[:, 0]), dim=-1),
                            torch.stack((zeros[:, 0], ones[:, 0], px[:, 0]), dim=-1),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.stack((zeros[:, 0], zeros[:, 0], ones[:, 0]), dim=-1),
                        ),
                        dim=1,
                    ),
                    torch.stack(
                        (
                            torch.stack((ones[:, 1], zeros[:, 1], -py[:, 1]), dim=-1),
                            torch.stack((zeros[:, 1], ones[:, 1], px[:, 1]), dim=-1),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.zeros((bsz, 3), device=q.device, dtype=q.dtype),
                            torch.stack((zeros[:, 1], zeros[:, 1], ones[:, 1]), dim=-1),
                        ),
                        dim=1,
                    ),
                ),
                dim=1,
            ).reshape(bsz, 12, 3)
            * assist_gate[:, None, None]
        )

        jac_hands_wb = torch.cat((jac_base, jac_joints), dim=-1)
        jac_com_full = self._kin.sub_mass_ratio[None, :, None] * torch.linalg.cross(
            axes_body, sub_com_body - anchors_body
        )
        jac_com_xy = jac_com_full[:, :, :2].transpose(1, 2)
        jac_com_wb = torch.cat(
            (torch.zeros((bsz, 2, 3), device=q.device, dtype=q.dtype), jac_com_xy), dim=-1
        )
        jac_wb = torch.cat((jac_hands_wb, jac_com_wb), dim=1)

        weighted = jac_wb * self._weights_ext[None, :, None]
        transpose = weighted.transpose(1, 2) * self._freedom_ext
        low, high = self._kin.bounds[:, 0], self._kin.bounds[:, 1]
        pull_all = (transpose @ task_vel[..., None]).squeeze(-1)
        room = torch.where(pull_all[:, 3:] >= 0.0, high - q, q - low)
        limit_w = ((room - IND_POS_MARGIN) / 0.055).clamp(0.08, 1.0)
        transpose = (
            transpose
            * torch.cat((torch.ones((bsz, 3), device=q.device), limit_w), dim=-1)[..., None]
        )

        normal = weighted @ transpose + self._reg_ext[None]
        sol = torch.linalg.solve(normal, task_vel[..., None])
        wb_rates = (transpose @ sol).squeeze(-1)

        # Nullspace posture regularization
        v_null = torch.zeros_like(wb_rates)
        v_null[:, 8] = 2.4 * (self._home_q[5] - q[:, 5])
        v_null[:, 9:23] = 0.25 * (self._home_q[6:20] - q[:, 6:20])
        null_sol = torch.linalg.solve(normal, (weighted @ v_null[..., None]))
        wb_rates = wb_rates + v_null - (transpose @ null_sol).squeeze(-1)

        # 2nd-order jerk-limited base filter
        raw_twist = (u[:, :3] * self._base_rate[None] + wb_rates[:, :3]).clamp(
            -self._base_rate[None], self._base_rate[None]
        )
        jerk = (
            (OMEGA_BASE**2) * (raw_twist - self._prev_base_cmd)
            - 2.0 * OMEGA_BASE * self._prev_base_acc
        ).clamp(-self._base_jerk[None], self._base_jerk[None])
        base_acc = (self._prev_base_acc + DT * jerk).clamp(
            -self._base_accel[None], self._base_accel[None]
        )
        twist_raw = self._prev_base_cmd + DT * base_acc
        twist = twist_raw.clamp(-self._base_rate[None], self._base_rate[None])
        sat = ((twist_raw >= self._base_rate[None]) & (base_acc > 0.0)) | (
            (twist_raw <= -self._base_rate[None]) & (base_acc < 0.0)
        )
        base_acc = torch.where(sat, 0.0, base_acc)

        rates = wb_rates[:, 3:].clone()
        h0 = self._home_q
        q_ref_waist = torch.stack(
            (
                torch.zeros(bsz, device=q.device),
                h0[1] + alpha,
                h0[2] - 2.0 * alpha,
                (h0[3] + alpha).clamp(low[3] + 0.02, high[3] - 0.02),
                torch.zeros(bsz, device=q.device),
            ),
            dim=-1,
        )
        q_ref_head = torch.stack((torch.zeros(bsz, device=q.device), -0.46 * crouch), dim=-1)
        rates[:, :5] = 8.0 * (q_ref_waist - q[:, :5])
        rates[:, -2:] = 5.0 * (q_ref_head - q[:, -2:])

        ratio = rates / self._joint_rate[None]
        arm_l = ratio[:, 6:13].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        arm_r = ratio[:, 13:20].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        ratio = torch.cat(
            (
                ratio[:, :6].clamp(-1.0, 1.0),
                ratio[:, 6:13] / arm_l,
                ratio[:, 13:20] / arm_r,
                ratio[:, 20:].clamp(-1.0, 1.0),
            ),
            dim=-1,
        )
        lead = IND_LEAD_TIME * self._joint_rate[None]
        raw_target = (q + lead * ratio.clamp(-1.0, 1.0)).clamp(low, high)
        margin = (0.05 * (high - low)).clamp(max=IND_POS_MARGIN)
        raw_target = torch.where(
            ratio.abs() > 1e-7, raw_target.clamp(low + margin, high - margin), raw_target
        )
        ema_target = self._prev_q_cmd + JOINT_SMOOTH_ALPHA * (raw_target - self._prev_q_cmd)
        slew_q = DT * self._joint_rate[None]
        q_cmd = ema_target.clamp(self._prev_q_cmd - slew_q, self._prev_q_cmd + slew_q)
        q_cmd = q_cmd.clamp(q - lead, q + lead).clamp(low, high)

        self._prev_q_cmd.copy_(q_cmd.detach())
        self._prev_base_cmd.copy_(twist.detach())
        self._prev_base_acc.copy_(base_acc.detach())
        self._prev_crouch.copy_(crouch.detach())
        self._prev_crouch_vel.copy_(crouch_vel.detach())
        self._applied_q_cmd.copy_(q_cmd.detach())

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        robot = self._env.scene[self.cfg.entity_name]
        bpose = robot.data.joint_pos[:, self._base_ids]
        q = robot.data.joint_pos[:, self._joint_ids]
        fk = self._kin.forward(q)
        self.latest_fk = fk

        u = self.cfg.residual_scale * self._raw_actions
        ws_b1 = torch.zeros_like(bpose[:, 0])
        state = getattr(self._env, "_industrial_state", None)
        oh_x = state["oh_pose"][:, 0] if state is not None else torch.full_like(bpose[:, 0], 2.55)
        if self.cfg.prior_scale > 0.0:
            head_top_z = fk["head_col_body"][:, 2] + HEAD_RADIUS
            guide = self._nominal_guide(head_top_z)
            if self.cfg.residual_scale <= 0.0:
                u_nav = (self.cfg.prior_scale * guide[:, :9]).clamp(-1.0, 1.0)
                u_cr = guide[:, 9].clamp(0.0, 1.0)
            else:
                ws_b1 = ((bpose[:, 0] - (oh_x + 0.21)) / 0.07).clamp(0.0, 1.0) * (
                    self._prev_crouch < 0.08
                ).float()
                ws_blend = ws_b1[:, None]
                prior_nav = (1.0 - ws_blend) * self.cfg.prior_scale * guide[
                    :, :9
                ] + ws_blend * self._ws_bias
                res_w = ((1.0 - ws_blend) * 0.25 + ws_blend * 1.00) * self.cfg.residual_scale
                u_nav = (prior_nav + res_w * self._raw_actions[:, :9]).clamp(-1.0, 1.0)
                u_cr = (
                    (1.0 - ws_b1) * guide[:, 9]
                    + 0.30
                    * (1.0 - 0.85 * ws_b1)
                    * self.cfg.residual_scale
                    * self._raw_actions[:, 9]
                ).clamp(0.0, 1.0)
            u = torch.cat((u_nav, u_cr[:, None]), dim=-1)
        else:
            u = u.clamp(-1.0, 1.0)

        self._decode_wbc(u, q, fk)

        # Rotate base twist from body frame to world planar frame + hard perimeter/table/gantry stop
        byaw = bpose[:, 2]
        c, s = torch.cos(byaw), torch.sin(byaw)
        vx_w = c * self._prev_base_cmd[:, 0] - s * self._prev_base_cmd[:, 1]
        vy_w = s * self._prev_base_cmd[:, 0] + c * self._prev_base_cmd[:, 1]
        vx_w = torch.where((ws_b1 > 0.1) & (bpose[:, 0] <= oh_x + 0.22) & (vx_w < 0.0), 0.0, vx_w)
        vx_w = torch.where((bpose[:, 0] >= BASE_STOP_X) & (vx_w > 0.0), 0.0, vx_w)
        vx_w = torch.where((bpose[:, 0] <= -0.55) & (vx_w < 0.0), 0.0, vx_w)
        vy_w = torch.where((bpose[:, 1] >= CORRIDOR_HALF_Y - 0.23) & (vy_w > 0.0), 0.0, vy_w)
        vy_w = torch.where((bpose[:, 1] <= -(CORRIDOR_HALF_Y - 0.23)) & (vy_w < 0.0), 0.0, vy_w)
        self._applied_base_vel_w.copy_(
            torch.stack((vx_w, vy_w, self._prev_base_cmd[:, 2]), dim=-1).detach()
        )

    def apply_actions(self) -> None:
        robot = self._env.scene[self.cfg.entity_name]
        robot.set_joint_velocity_target(self._applied_base_vel_w, joint_ids=self._base_ids)
        robot.set_joint_position_target(self._applied_q_cmd, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = _all_env_ids(self._env, env_ids)
        robot = self._env.scene[self.cfg.entity_name]
        q = robot.data.joint_pos[:, self._joint_ids]
        self._raw_actions[ids] = 0.0
        self._prev_q_cmd[ids] = q[ids]
        self._applied_q_cmd[ids] = q[ids]
        self._prev_base_cmd[ids] = 0.0
        self._prev_base_acc[ids] = 0.0
        self._prev_crouch[ids] = 0.0
        self._prev_crouch_vel[ids] = 0.0
        self._applied_base_vel_w[ids] = 0.0
        self.latest_fk = self._kin.forward(q)
