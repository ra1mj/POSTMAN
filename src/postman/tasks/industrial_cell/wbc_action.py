"""Native mjlab ActionTerm for Luna 680 25-DoF Tri-Anchor coupled whole-body control."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from postman.asset_zoo.robots.luna_680 import HEAD_RADIUS, LUNA_BASE_JOINTS
from postman.luna.model import DT, HOME, JOINTS, LunaModel, default_urdf

from .industrial_scene import BASE_STOP_X, CORRIDOR_HALF_Y
from .kinematics_torch import BatchedLunaKinematics, rpy_to_rotmat
from .self_collision import HEAD_J2_MIN_SAFE, BatchedLunaSelfCollision

BASE_ACCEL = (0.42, 0.38, 0.65)
BASE_JERK = (2.2, 2.0, 3.2)
COM_WBC_GAIN = 2.8
JOINT_SMOOTH_ALPHA = 0.72
OMEGA_BASE = 6.5
OMEGA_THORAX = 7.0
OMEGA_EE = 11.0
OMEGA_JOINT = 13.0
THORAX_MAX_VEL = (1.1, 1.6, 2.0)
THORAX_MAX_ACC = (3.5, 5.0, 6.0)
EE_U_MAX_VEL = 3.2
EE_U_MAX_ACC = 14.0
JOINT_ACCEL_MULT = 9.0

IND_ROT_GAIN = 1.8
IND_XYZ_GAIN = 7.2
THORAX_POS_GAIN = 6.2
THORAX_ROT_GAIN = 5.4
IND_DAMPING = 0.015
IND_POS_MARGIN = 0.015

IND_MAX_CROUCH = 0.72
IND_ACTION_DIM = 14
IND_BASE_RATE = (0.46, 0.38, 0.72)
EE_THORAX_OFFSET = (0.36, 0.36, 0.24)
EE_YAW_MAX = 0.65
IND_LEAD_TIME = 0.15

ADMITTANCE_DEADZONE_N = 14.0
ADMITTANCE_STIFFNESS = 1400.0
ADMITTANCE_MAX_M = 0.020
ADMITTANCE_EMA = 0.45

IND_JOINT_RATE = (0.30, 0.85, 1.65, 0.85, 0.30, 0.65, *[1.55] * 14, 0.50, 0.50)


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


def _rotate_xy_vec(xy: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c = torch.cos(angle)
    s = torch.sin(angle)
    while c.ndim < xy.ndim - 1:
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


@dataclass(kw_only=True)
class LunaIndustrialWbcActionCfg(ActionTermCfg):
    """Configuration for 14-D Tri-Anchor task/ego-space -> 25-DoF coupled Luna 680 WBC action."""

    prior_scale: float = 1.0
    residual_scale: float = 1.0
    min_hand_z: float = 0.870

    def build(self, env) -> LunaIndustrialWbcAction:
        return LunaIndustrialWbcAction(self, env)


class LunaIndustrialWbcAction(ActionTerm):
    """Coupled 25-DoF Tri-Anchor DLS WBC with thorax-frame EEs and contact admittance."""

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
        self._sc = BatchedLunaSelfCollision(self._kin)

        luna = LunaModel(default_urdf(), meshes=False)
        self._home_q = torch.tensor(HOME, device=self.device, dtype=torch.float32)
        self._q_overhead_l = torch.tensor(
            [1.75, 0.72, -2.65, -0.95, -0.55, -0.15, 0.16], device=self.device, dtype=torch.float32
        )
        self._q_overhead_r = torch.tensor(
            [-1.75, 0.72, 2.65, -0.95, 0.55, -0.15, -0.16], device=self.device, dtype=torch.float32
        )
        home_fk = self._kin.forward(self._home_q[None], include_bodies=True)
        self._home_hands = home_fk["hands_body"][0].detach().clone()
        self._home_ee_b = home_fk["ee_pos_b"][0].detach().clone()
        self._home_ee_rots_b = home_fk["ee_rot_b"][0].detach().clone()
        self._home_thorax_pos = home_fk["thorax_pos_b"][0].detach().clone()
        self._home_thorax_rot = home_fk["thorax_rot_b"][0].detach().clone()
        self._home_ee_th = home_fk["ee_pos_th"][0].detach().clone()
        self._home_ee_rots_th = home_fk["ee_rot_th"][0].detach().clone()
        self._home_com_xy = home_fk["com_body_xy"][0].detach().clone()
        del luna

        self._base_rate = torch.tensor(IND_BASE_RATE, device=self.device, dtype=torch.float32)
        self._base_accel = (
            torch.tensor(BASE_ACCEL, device=self.device, dtype=torch.float32) * 1.75
        )
        self._base_jerk = torch.tensor(BASE_JERK, device=self.device, dtype=torch.float32) * 2.0
        self._thorax_max_vel = torch.tensor(
            THORAX_MAX_VEL, device=self.device, dtype=torch.float32
        )
        self._thorax_max_acc = torch.tensor(
            THORAX_MAX_ACC, device=self.device, dtype=torch.float32
        )
        self._joint_rate = torch.tensor(IND_JOINT_RATE, device=self.device, dtype=torch.float32)
        self._joint_accel = self._joint_rate * JOINT_ACCEL_MULT
        self._ee_offset = torch.tensor(EE_THORAX_OFFSET, device=self.device, dtype=torch.float32)

        # Workstation hover bias (relative to EE home in thorax frame):
        # [u_th(3): 0,0,0 | L(4): x_fwd, inward_y, hover_z, yaw | R(4): ...]
        self._ws_th_bias = torch.tensor(
            [0.0, 0.08, 0.0], device=self.device, dtype=torch.float32
        )[None]
        self._ws_ee_bias = torch.tensor(
            [
                0.04,
                -0.21,
                0.20,
                0.0,
                0.04,
                0.21,
                0.20,
                0.0,
            ],
            device=self.device,
            dtype=torch.float32,
        )[None]

        base_assist = torch.tensor([0.04, 0.04, 0.04], device=self.device, dtype=torch.float32)
        waist_freedom = torch.tensor(
            [0.35, 0.85, 0.95, 0.85, 0.45, 0.75], device=self.device, dtype=torch.float32
        )
        arm_freedom = torch.ones(14, device=self.device, dtype=torch.float32)
        head_freedom = torch.zeros(2, device=self.device, dtype=torch.float32)
        self._freedom_ext = torch.cat((base_assist, waist_freedom, arm_freedom, head_freedom))[
            None, :, None
        ]

        # 20 task rows: EE_L(6) + EE_R(6) + Thorax(6) + CoM(2)
        ee_w = [1.0, 1.0, 1.0, 0.08, 0.08, 0.28]
        th_w = [0.55, 0.45, 0.85, 0.30, 0.45, 0.50]
        com_w = [0.08, 0.08]
        self._weights_ext = torch.tensor(
            ee_w * 2 + th_w + com_w, device=self.device, dtype=torch.float32
        )
        self._reg_ext = torch.eye(20, device=self.device, dtype=torch.float32) * (
            IND_DAMPING**2
        )

        bsz = self.num_envs
        with torch.inference_mode(False):
            self._raw_actions = torch.zeros((bsz, IND_ACTION_DIM), device=self.device)
            self._prev_q_cmd = self._home_q[None].expand(bsz, -1).clone()
            self._prev_q_vel = torch.zeros((bsz, len(JOINTS)), device=self.device)
            self._prev_base_cmd = torch.zeros((bsz, 3), device=self.device)
            self._prev_base_acc = torch.zeros((bsz, 3), device=self.device)
            self._prev_thorax_u = torch.zeros((bsz, 3), device=self.device)
            self._prev_thorax_vel = torch.zeros((bsz, 3), device=self.device)
            self._prev_ee_u = torch.zeros((bsz, 8), device=self.device)
            self._prev_ee_vel = torch.zeros((bsz, 8), device=self.device)
            self._prev_crouch = torch.zeros(bsz, device=self.device)
            self._prev_adm_b = torch.zeros((bsz, 2, 3), device=self.device)
            self._applied_base_vel_w = torch.zeros((bsz, 3), device=self.device)
            self._applied_q_cmd = self._prev_q_cmd.clone()
        self.latest_fk: dict[str, torch.Tensor] = self._kin.forward(
            self._prev_q_cmd, include_bodies=True
        )
        init_h = self._sc.clearances(self._prev_q_cmd).min(dim=-1)
        self.latest_self_collision: dict[str, torch.Tensor] = {
            "min_clearance": init_h.values.detach(),
            "worst_pair_idx": init_h.indices.detach(),
            "cbf_active": torch.zeros(bsz, device=self.device, dtype=torch.bool),
            "cbf_delta_norm": torch.zeros(bsz, device=self.device),
            "shield_triggered": torch.zeros(bsz, device=self.device, dtype=torch.bool),
            "min_path_clearance": init_h.values.detach(),
        }
        self.latest_cmd_anchors: dict[str, torch.Tensor] = {
            "base_cmd": self._prev_base_cmd,
            "thorax_pos_des_b": self._home_thorax_pos[None].expand(bsz, 3),
            "thorax_rot_des_b": self._home_thorax_rot[None].expand(bsz, 3, 3),
            "thorax_dz_des": torch.zeros(bsz, device=self.device),
            "thorax_pitch_des": torch.zeros(bsz, device=self.device),
            "thorax_yaw_des": torch.zeros(bsz, device=self.device),
            "ee_pos_des_th": self._home_ee_th[None].expand(bsz, 2, 3),
            "ee_yaw_des_th": torch.zeros((bsz, 2), device=self.device),
            "adm_deflection_b": self._prev_adm_b,
        }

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
    def home_ee_th(self) -> torch.Tensor:
        return self._home_ee_th

    @property
    def home_ee_rots_th(self) -> torch.Tensor:
        return self._home_ee_rots_th

    @property
    def home_thorax_pos(self) -> torch.Tensor:
        return self._home_thorax_pos

    @property
    def home_thorax_rot(self) -> torch.Tensor:
        return self._home_thorax_rot

    @property
    def home_com_xy(self) -> torch.Tensor:
        return self._home_com_xy

    @property
    def base_rate(self) -> torch.Tensor:
        return self._base_rate

    def _nominal_guide(self, head_top_z: torch.Tensor) -> torch.Tensor:
        """SE(2) active-bollard slalom & plateau gantry Tri-Anchor guide (14 dims)."""
        state = getattr(self._env, "_industrial_state", None)
        if state is None:
            return torch.zeros((self.num_envs, IND_ACTION_DIM), device=self.device)

        robot = self._env.scene[self.cfg.entity_name]
        bpose = robot.data.joint_pos[:, self._base_ids]
        bx, by, byaw = bpose[:, 0], bpose[:, 1], bpose[:, 2]
        bxy = bpose[:, :2]

        stand_xy = torch.stack((torch.full_like(bx, 3.05), torch.zeros_like(by)), dim=-1)
        to_stand_w = stand_xy - bxy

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
        gantry_wait = (bx > oh_x - 0.80) & (bx < oh_x + 0.24) & (head_top_z > oh_z - 0.035)
        standup_wait = (bx > oh_x + 0.20) & (bx < oh_x + 0.36) & (self._prev_crouch > 0.08)
        vx_w = torch.where(gantry_wait | standup_wait, torch.zeros_like(vx_w), vx_w)

        c, s = torch.cos(byaw), torch.sin(byaw)
        vx_b = ((c * vx_w + s * vy_w) / self._base_rate[0]).clamp(-1.0, 1.0)
        vy_b = ((-s * vx_w + c * vy_w) / self._base_rate[1]).clamp(-1.0, 1.0)

        yaw_err = torch.remainder(0.0 - byaw + torch.pi, 2.0 * torch.pi) - torch.pi
        wz = ((1.6 * yaw_err) / self._base_rate[2]).clamp(-1.0, 1.0)

        tuck = (bx < oh_x + 0.20).float()
        reach = ((bx - (oh_x + 0.20)) / 0.14).clamp(0.0, 1.0)
        # Tuck hands inside 0.23m chassis width (clear of bollards) & ahead of torso (0 self-coll)
        dx_ee = -0.24 * tuck + 0.04 * reach
        dy_left = -0.10 * tuck
        dy_right = 0.10 * tuck
        dz_ee = 0.32 * tuck + 0.42 * reach
        pitch_crouch = 0.78 * crouch
        zeros = torch.zeros_like(vx_b)

        return torch.stack(
            (
                vx_b,
                vy_b,
                wz,
                -0.94 * crouch,
                pitch_crouch,
                zeros,
                dx_ee,
                dy_left,
                dz_ee,
                zeros,
                dx_ee,
                dy_right,
                dz_ee,
                zeros,
            ),
            dim=-1,
        )

    def _read_ee_contact_forces_body(self, byaw: torch.Tensor) -> torch.Tensor:
        """Read reaction force ON left/right tactile paddles expressed in base_link [B, 2, 3]."""
        sensors = self._env.scene.sensors
        if "left_ee_tote" not in sensors or "right_ee_tote" not in sensors:
            return torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=torch.float32)
        f_l_w = -sensors["left_ee_tote"].data.force[:, 0, :]
        f_r_w = -sensors["right_ee_tote"].data.force[:, 0, :]
        if "ee_table" in sensors:
            f_tbl = -sensors["ee_table"].data.force
            if f_tbl.shape[1] >= 2:
                f_l_w = f_l_w + f_tbl[:, 0, :]
                f_r_w = f_r_w + f_tbl[:, 1, :]
        f_w = torch.nan_to_num(
            torch.stack((f_l_w, f_r_w), dim=1), nan=0.0, posinf=120.0, neginf=-120.0
        )
        f_xy_b = _rotate_xy_vec(f_w[:, :, :2], -byaw)
        return torch.cat((f_xy_b, f_w[:, :, 2:3]), dim=-1)

    def _decode_wbc(
        self,
        u: torch.Tensor,
        q: torch.Tensor,
        byaw: torch.Tensor,
        fk: dict[str, torch.Tensor],
        base_assist_mask: torch.Tensor,
        overhead_reach_mask: torch.Tensor | None = None,
    ) -> None:
        bsz = q.shape[0]
        ee_pos_b = fk["ee_pos_b"]
        ee_rot_b = fk["ee_rot_b"]
        thorax_pos_b = fk["thorax_pos_b"]
        thorax_rot_b = fk["thorax_rot_b"]
        axes_body = fk["axes_body"]
        anchors_body = fk["anchors_body"]
        com_body_xy = fk["com_body_xy"]
        sub_com_body = fk["sub_com_body"]

        ov_mask = (
            overhead_reach_mask[:, None]
            if overhead_reach_mask is not None
            else torch.zeros((bsz, 1), device=q.device, dtype=q.dtype)
        )

        # 2nd-order critically damped Thorax Anchor filter (dz_th, pitch_th, yaw_th)
        # Keep w * DT <= 0.50 for discrete-time critical damping (zero ringing) while raising
        # velocity/accel ceiling in ego/language mode so motions reach full amplitude smoothly.
        w_th = OMEGA_THORAX + 2.5 * ov_mask
        th_max_vel = self._thorax_max_vel[None] * (1.0 + 0.90 * ov_mask)
        th_max_acc = self._thorax_max_acc[None] * (1.0 + 0.80 * ov_mask)
        u_th_cmd = u[:, 3:6].clamp(-1.0, 1.0)
        acc_th = (
            (w_th**2) * (u_th_cmd - self._prev_thorax_u) - 2.0 * w_th * self._prev_thorax_vel
        ).clamp(-th_max_acc, th_max_acc)
        vel_th = (self._prev_thorax_vel + DT * acc_th).clamp(-th_max_vel, th_max_vel)
        u_th_raw = self._prev_thorax_u + DT * vel_th
        u_th = u_th_raw.clamp(-1.0, 1.0)
        hit_th = ((u_th_raw <= -1.0) & (vel_th < 0.0)) | ((u_th_raw >= 1.0) & (vel_th > 0.0))
        vel_th = torch.where(hit_th, 0.0, vel_th)

        u_dz, u_pitch, u_yaw = u_th[:, 0], u_th[:, 1], u_th[:, 2]
        dz_th = torch.where(u_dz <= 0.0, 0.30 * u_dz, 0.04 * u_dz)
        pitch_th = torch.where(u_pitch >= 0.0, 0.36 * u_pitch, 0.18 * u_pitch)
        yaw_th = 0.55 * u_yaw

        crouch_drop = (-dz_th).clamp(min=0.0)
        crouch_frac = (crouch_drop / 0.28).clamp(0.0, 1.0)
        alpha = (2.73 * crouch_drop).clamp(0.0, IND_MAX_CROUCH)

        zeros_b = torch.zeros(bsz, device=q.device, dtype=q.dtype)
        thorax_pos_des_b = torch.stack(
            (
                self._home_thorax_pos[0] + 0.10 * crouch_drop + 0.25 * torch.sin(pitch_th),
                self._home_thorax_pos[1].expand(bsz),
                self._home_thorax_pos[2] + dz_th - 0.25 * (1.0 - torch.cos(pitch_th)),
            ),
            dim=-1,
        )
        thorax_rot_des_b = rpy_to_rotmat(torch.stack((zeros_b, pitch_th, yaw_th), dim=-1))

        # 2nd-order critically damped C2 filter for Dual-EE Anchor targets in Thorax Frame
        w_ee = OMEGA_EE + 1.0 * ov_mask
        ee_max_vel = EE_U_MAX_VEL * (1.0 + 0.65 * ov_mask)
        ee_max_acc = EE_U_MAX_ACC * (1.0 + 0.50 * ov_mask)
        u_ee_cmd = u[:, 6:14].clamp(-1.0, 1.0)
        acc_ee = (
            (w_ee**2) * (u_ee_cmd - self._prev_ee_u) - 2.0 * w_ee * self._prev_ee_vel
        ).clamp(-ee_max_acc, ee_max_acc)
        vel_ee = (self._prev_ee_vel + DT * acc_ee).clamp(-ee_max_vel, ee_max_vel)
        u_ee_raw = self._prev_ee_u + DT * vel_ee
        u_ee = u_ee_raw.clamp(-1.0, 1.0)
        hit_ee = ((u_ee_raw <= -1.0) & (vel_ee < 0.0)) | ((u_ee_raw >= 1.0) & (vel_ee > 0.0))
        vel_ee = torch.where(hit_ee, 0.0, vel_ee)

        u_ee_xyz = torch.stack((u_ee[:, 0:3], u_ee[:, 4:7]), dim=1)
        u_ee_yaw = torch.stack((u_ee[:, 3], u_ee[:, 7]), dim=1)
        ee_pos_des_th = self._home_ee_th[None] + u_ee_xyz * self._ee_offset[None, None]
        # Unlock full overhead arm lift (up to +0.96m above HOME, ~1.95m tall) in ego/language mode
        # while keeping industrial tote docking (m_task=1) 100% bit-for-bit unchanged.
        extra_up = torch.relu(u_ee_xyz[:, :, 2]) * (0.96 - self._ee_offset[2]) * ov_mask
        ez_raw = ee_pos_des_th[:, :, 2] + extra_up
        ez_th = torch.minimum(ez_raw.clamp(min=-0.40), 0.25 + 0.56 * ov_mask)
        overhead_frac = ((ez_th - 0.10) / 0.58).clamp(0.0, 1.0) * ov_mask

        ex_min = 0.14 - 0.09 * overhead_frac
        ex_th = torch.maximum(ee_pos_des_th[:, :, 0] - 0.28 * overhead_frac, ex_min)
        ey_l = ee_pos_des_th[:, 0, 1] + 0.14 * overhead_frac[:, 0]
        ey_r = ee_pos_des_th[:, 1, 1] - 0.14 * overhead_frac[:, 1]
        sep_y_th = ey_l - ey_r
        def_y_th = torch.relu(0.14 - sep_y_th)
        ey_th = torch.stack((ey_l + 0.5 * def_y_th, ey_r - 0.5 * def_y_th), dim=-1)
        ee_pos_des_th = torch.stack((ex_th, ey_th, ez_th), dim=-1)
        ee_yaw_des_th = (u_ee_yaw * EE_YAW_MAX).clamp(-EE_YAW_MAX, EE_YAW_MAX)

        # Transform EE Thorax targets to base_link + SuperMimic-style soft contact admittance
        p_ee_des_b = thorax_pos_des_b[:, None, :] + torch.bmm(
            ee_pos_des_th, thorax_rot_des_b.transpose(-1, -2)
        )
        f_on_ee_b = self._read_ee_contact_forces_body(byaw)
        f_mag = (f_on_ee_b.square().sum(dim=-1) + 1e-8).sqrt()
        f_excess = torch.relu(f_mag - ADMITTANCE_DEADZONE_N)
        f_eff = f_on_ee_b * (f_excess / f_mag.clamp(min=1e-4))[..., None]
        adm_target = (f_eff / ADMITTANCE_STIFFNESS).clamp(-ADMITTANCE_MAX_M, ADMITTANCE_MAX_M)
        adm_b = (1.0 - ADMITTANCE_EMA) * self._prev_adm_b + ADMITTANCE_EMA * adm_target

        z_min_guard = float(self.cfg.min_hand_z) * (1.0 - 0.30 * crouch_frac[:, None])
        p_ee_des_b = torch.cat(
            (
                (p_ee_des_b[:, :, :2] + adm_b[:, :, :2]).clamp(min=-0.80, max=0.95),
                (p_ee_des_b[:, :, 2:3] + adm_b[:, :, 2:3]).clamp(min=z_min_guard[:, :, None]),
            ),
            dim=-1,
        )
        zeros_e2 = torch.zeros_like(ee_yaw_des_th)
        # Pitch forearm/hand smoothly upward during overhead reach so wrist joints never jam
        ee_pitch_th = -1.15 * overhead_frac
        orient_rot_th = rpy_to_rotmat(
            torch.stack((zeros_e2, ee_pitch_th, ee_yaw_des_th), dim=-1)
        )
        R_ee_des_b = thorax_rot_des_b[:, None] @ orient_rot_th @ self._home_ee_rots_th[None]

        # Base assist gate helps autonomous pocket fine-tuning when base anchor is not human-locked
        mean_reach = torch.hypot(
            torch.relu(p_ee_des_b[:, :, 0].mean(dim=-1) - self._home_ee_b[:, 0].mean() - 0.04),
            torch.relu(p_ee_des_b[:, :, 1].mean(dim=-1).abs() - 0.04),
        )
        assist_gate = (mean_reach / 0.08).clamp(0.0, 1.0) * base_assist_mask

        # 20-row Tri-Anchor task velocity: EE_L(6) + EE_R(6) + Thorax(6) + CoM_xy(2)
        xyz_ee_err = p_ee_des_b - ee_pos_b
        rpy_ee_err = _anisotropic_angle_error(R_ee_des_b, ee_rot_b)
        # Relax EE orientation stiffness during high overhead lift so shoulder flips smoothly up
        rot_scale = (1.0 - 0.85 * overhead_frac)[..., None]
        ee_vel = torch.cat(
            (IND_XYZ_GAIN * xyz_ee_err, IND_ROT_GAIN * rot_scale * rpy_ee_err), dim=-1
        ).reshape(bsz, 12)

        th_xyz_err = thorax_pos_des_b - thorax_pos_b
        th_rpy_err = _anisotropic_angle_error(thorax_rot_des_b, thorax_rot_b)
        th_vel = torch.cat((THORAX_POS_GAIN * th_xyz_err, THORAX_ROT_GAIN * th_rpy_err), dim=-1)
        com_vel = -COM_WBC_GAIN * (com_body_xy - self._home_com_xy[None])
        task_vel = torch.cat((ee_vel, th_vel, com_vel), dim=-1) * self._weights_ext[None]

        # Dual EE Jacobian
        dir_ee = ee_pos_b[:, :, None] - anchors_body[:, None]
        jac_ee_pos = torch.linalg.cross(axes_body[:, None].expand_as(dir_ee), dir_ee)
        jac_ee_rot = axes_body[:, None].expand_as(jac_ee_pos)
        jac_joints_ee = (
            (torch.cat((jac_ee_pos, jac_ee_rot), dim=-1) * self._kin.chain)
            .transpose(-1, -2)
            .reshape(bsz, 12, 22)
        )
        px, py = ee_pos_b[:, :, 0], ee_pos_b[:, :, 1]
        zeros, ones = torch.zeros_like(px), torch.ones_like(px)
        jac_base_ee = (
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
        jac_ee_wb = torch.cat((jac_base_ee, jac_joints_ee), dim=-1)

        # Thorax (torso_link) Jacobian (waist joints 0..5 only, relative to base_link)
        dir_th = thorax_pos_b[:, None] - anchors_body
        jac_th_pos = torch.linalg.cross(axes_body, dir_th)
        jac_th_joints = (
            (torch.cat((jac_th_pos, axes_body), dim=-1) * self._kin.thorax_chain)
            .transpose(-1, -2)
        )  # [B, 6, 22]
        jac_th_wb = torch.cat(
            (torch.zeros((bsz, 6, 3), device=q.device, dtype=q.dtype), jac_th_joints), dim=-1
        )

        jac_com_full = self._kin.sub_mass_ratio[None, :, None] * torch.linalg.cross(
            axes_body, sub_com_body - anchors_body
        )
        jac_com_xy = jac_com_full[:, :, :2].transpose(1, 2)
        jac_com_wb = torch.cat(
            (torch.zeros((bsz, 2, 3), device=q.device, dtype=q.dtype), jac_com_xy), dim=-1
        )
        jac_wb = torch.cat((jac_ee_wb, jac_th_wb, jac_com_wb), dim=1)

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

        # Cohesive pantograph + arm posture nullspace regularization (zero overwrite on waist J1-J6)
        h0 = self._home_q
        q_ref_waist = torch.stack(
            (
                zeros_b,
                h0[1] + alpha,
                h0[2] - 2.0 * alpha,
                (h0[3] + alpha - pitch_th).clamp(low[3] + 0.02, high[3] - 0.02),
                zeros_b,
                yaw_th,
            ),
            dim=-1,
        )
        v_null = torch.zeros_like(wb_rates)
        v_null[:, 3:9] = 1.8 * (q_ref_waist - q[:, :6])
        ov_l = overhead_frac[:, 0:1]
        ov_r = overhead_frac[:, 1:2]
        q_ref_l = (1.0 - ov_l) * h0[6:13] + ov_l * self._q_overhead_l
        q_ref_r = (1.0 - ov_r) * h0[13:20] + ov_r * self._q_overhead_r
        v_null[:, 9:16] = (0.25 + 2.40 * ov_l) * (q_ref_l - q[:, 6:13])
        v_null[:, 16:23] = (0.25 + 2.40 * ov_r) * (q_ref_r - q[:, 13:20])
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
        # Smooth overhead shoulder synergy (active ONLY in ego/language mode, ez_th > 0.1m)
        # Escapes the 7-DoF elbow-down local minimum so arms sweep high above head (~1.9m)
        syn_l = (overhead_frac[:, 0:1].clamp(0.0, 1.0) ** 0.75) * 0.94
        syn_r = (overhead_frac[:, 1:2].clamp(0.0, 1.0) ** 0.75) * 0.94
        # Modulate overhead arm pose with horizontal (x, y) & yaw commands (e.g. high waving)
        q_syn_l = self._q_overhead_l[None].clone().expand(bsz, 7).clone()
        q_syn_r = self._q_overhead_r[None].clone().expand(bsz, 7).clone()
        q_syn_l[:, 0] = (q_syn_l[:, 0] + 0.45 * u_ee_xyz[:, 0, 0]).clamp(-2.6, 2.6)
        q_syn_r[:, 0] = (q_syn_r[:, 0] - 0.45 * u_ee_xyz[:, 1, 0]).clamp(-2.6, 2.6)
        q_syn_l[:, 1] = (
            h0[7]
            + (self._q_overhead_l[1] - h0[7]) * (0.30 + 0.70 * overhead_frac[:, 0])
            - 0.40 * u_ee_xyz[:, 0, 1]
        ).clamp(-1.8, 1.8)
        q_syn_r[:, 1] = (
            h0[14]
            + (self._q_overhead_r[1] - h0[14]) * (0.30 + 0.70 * overhead_frac[:, 1])
            + 0.40 * u_ee_xyz[:, 1, 1]
        ).clamp(-1.8, 1.8)
        q_syn_l[:, 2] = (
            h0[8] + (self._q_overhead_l[2] - h0[8]) * overhead_frac[:, 0]
        ).clamp(-2.9, 2.9)
        q_syn_r[:, 2] = (
            h0[15] + (self._q_overhead_r[2] - h0[15]) * overhead_frac[:, 1]
        ).clamp(-2.9, 2.9)
        q_syn_l[:, 3] = (
            h0[9]
            + (self._q_overhead_l[3] - h0[9]) * overhead_frac[:, 0]
            - 0.30 * u_ee_xyz[:, 0, 1].abs()
        ).clamp(-2.2, 0.5)
        q_syn_r[:, 3] = (
            h0[16]
            + (self._q_overhead_r[3] - h0[16]) * overhead_frac[:, 1]
            - 0.30 * u_ee_xyz[:, 1, 1].abs()
        ).clamp(-2.2, 0.5)
        q_syn_l[:, 6] = (q_syn_l[:, 6] + 0.65 * u_ee_yaw[:, 0]).clamp(-1.4, 1.4)
        q_syn_r[:, 6] = (q_syn_r[:, 6] + 0.65 * u_ee_yaw[:, 1]).clamp(-1.4, 1.4)

        rates[:, 6:13] = (1.0 - syn_l) * rates[:, 6:13] + syn_l * (5.2 * (q_syn_l - q[:, 6:13]))
        rates[:, 13:20] = (1.0 - syn_r) * rates[:, 13:20] + syn_r * (5.2 * (q_syn_r - q[:, 13:20]))

        q_ref_head = torch.stack(
            (zeros_b, (-0.34 * crouch_frac + 0.20 * pitch_th).clamp(HEAD_J2_MIN_SAFE, 0.35)),
            dim=-1,
        )
        rates[:, -2:] = 5.0 * (q_ref_head - q[:, -2:])

        # Allow responsive tracking speeds in ego/language mode (m_task == 0) while keeping
        # smooth C2 acceleration limits (industrial docking m_task == 1 is unchanged).
        eff_rate = self._joint_rate[None].expand(bsz, -1).clone()
        ov_peak = ov_mask * overhead_frac.amax(dim=-1, keepdim=True)
        waist_boost = 1.0 + 0.35 * ov_mask
        arm_boost = 1.0 + 0.25 * ov_mask + 0.55 * ov_peak
        eff_rate[:, :6] = eff_rate[:, :6] * waist_boost
        eff_rate[:, 6:20] = eff_rate[:, 6:20] * arm_boost
        eff_accel = self._joint_accel[None] * (1.0 + 0.30 * ov_peak)
        eff_lead_t = IND_LEAD_TIME * (1.0 + 0.35 * ov_peak)

        ratio = rates / eff_rate
        waist_s = ratio[:, :6].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        arm_l = ratio[:, 6:13].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        arm_r = ratio[:, 13:20].abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        ratio = torch.cat(
            (
                ratio[:, :6] / waist_s,
                ratio[:, 6:13] / arm_l,
                ratio[:, 13:20] / arm_r,
                ratio[:, 20:].clamp(-1.0, 1.0),
            ),
            dim=-1,
        )
        scaled_rates = ratio.clamp(-1.0, 1.0) * eff_rate

        # Layer 1B (Stage 1): Smooth Velocity-Damper CBF-QP Self-Collision Filter
        cbf_rates, cbf_info = self._sc.filter_joint_rates(q, scaled_rates, fk, eff_rate.amax(dim=0))

        safe_low = self._sc.safe_low[None]
        safe_high = self._sc.safe_high[None]
        lead = eff_lead_t * eff_rate
        raw_target = (q + eff_lead_t * cbf_rates).clamp(safe_low, safe_high)
        margin = (0.05 * (safe_high - safe_low)).clamp(max=IND_POS_MARGIN)
        raw_target = torch.where(
            cbf_rates.abs() > 1e-7,
            raw_target.clamp(safe_low + margin, safe_high - margin),
            raw_target,
        )

        # C2 2nd-order critically damped acceleration-limited joint trajectory filter
        acc_q = (
            (OMEGA_JOINT**2) * (raw_target - self._prev_q_cmd)
            - 2.0 * OMEGA_JOINT * self._prev_q_vel
        ).clamp(-eff_accel, eff_accel)
        q_vel_cmd = (self._prev_q_vel + DT * acc_q).clamp(-eff_rate, eff_rate)
        slew_q = DT * eff_rate
        q_cmd = (self._prev_q_cmd + DT * q_vel_cmd).clamp(
            self._prev_q_cmd - slew_q, self._prev_q_cmd + slew_q
        )
        q_cmd = q_cmd.clamp(q - lead, q + lead).clamp(safe_low, safe_high)

        # Layer 1B (Stage 2): Predictive Multi-Substep Hard-Invariant Self-Collision Shield
        q_cmd, shield_info = self._sc.enforce_safe_target(
            q, q_cmd, slew_limits=slew_q.amax(dim=0), cur_min_clearance=cbf_info["min_clearance"]
        )
        q_vel_eff = ((q_cmd - self._prev_q_cmd) / DT).clamp(-eff_rate, eff_rate)

        self._prev_q_cmd.copy_(q_cmd.detach())
        self._prev_q_vel.copy_(q_vel_eff.detach())
        self._prev_base_cmd.copy_(twist.detach())
        self._prev_base_acc.copy_(base_acc.detach())
        self._prev_thorax_u.copy_(u_th.detach())
        self._prev_thorax_vel.copy_(vel_th.detach())
        self._prev_ee_u.copy_(u_ee.detach())
        self._prev_ee_vel.copy_(vel_ee.detach())
        self._prev_crouch.copy_(crouch_frac.detach())
        self._prev_adm_b.copy_(adm_b.detach())
        self._applied_q_cmd.copy_(q_cmd.detach())

        self.latest_self_collision = {
            "min_clearance": cbf_info["min_clearance"].detach(),
            "worst_pair_idx": cbf_info["worst_pair_idx"].detach(),
            "cbf_active": cbf_info["cbf_active"].detach(),
            "cbf_delta_norm": cbf_info["cbf_delta_norm"].detach(),
            "shield_triggered": shield_info["shield_triggered"].detach(),
            "min_path_clearance": shield_info["min_path_clearance"].detach(),
        }

        self.latest_cmd_anchors = {
            "base_cmd": twist.detach(),
            "thorax_pos_des_b": thorax_pos_des_b.detach(),
            "thorax_rot_des_b": thorax_rot_des_b.detach(),
            "thorax_dz_des": dz_th.detach(),
            "thorax_pitch_des": pitch_th.detach(),
            "thorax_yaw_des": yaw_th.detach(),
            "ee_pos_des_th": ee_pos_des_th.detach(),
            "ee_yaw_des_th": ee_yaw_des_th.detach(),
            "adm_deflection_b": adm_b.detach(),
        }

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        robot = self._env.scene[self.cfg.entity_name]
        bpose = robot.data.joint_pos[:, self._base_ids]
        byaw = bpose[:, 2]
        q = robot.data.joint_pos[:, self._joint_ids]
        fk = self._kin.forward(q, include_bodies=True)
        self.latest_fk = fk

        state = getattr(self._env, "_industrial_state", None)
        oh_x = state["oh_pose"][:, 0] if state is not None else torch.full_like(bpose[:, 0], 2.55)
        ego_cmd = state["ego_cmd"] if state is not None else None
        ego_mask = state["ego_mask"] if state is not None else None

        ws_b1 = torch.zeros_like(bpose[:, 0])
        base_assist_mask = torch.ones_like(bpose[:, 0])

        if self.cfg.prior_scale > 0.0:
            head_top_z = fk["head_col_body"][:, 2] + HEAD_RADIUS
            guide = self._nominal_guide(head_top_z)
            if self.cfg.residual_scale <= 0.0:
                if ego_mask is not None and ego_cmd is not None:
                    # Honor explicit ego commands directly when residual is disabled
                    u = torch.where(
                        torch.cat(
                            (
                                ego_mask[:, 0:1].expand(-1, 3),
                                ego_mask[:, 1:2].expand(-1, 3),
                                ego_mask[:, 2:3].expand(-1, 4),
                                ego_mask[:, 3:4].expand(-1, 4),
                            ),
                            dim=-1,
                        )
                        > 0.5,
                        ego_cmd,
                        guide,
                    ).clamp(-1.0, 1.0)
                else:
                    u = guide.clamp(-1.0, 1.0)
            else:
                ws_b1 = ((bpose[:, 0] - (oh_x + 0.21)) / 0.07).clamp(0.0, 1.0) * (
                    self._prev_crouch < 0.08
                ).float()
                ws_blend = ws_b1[:, None]
                prior_base = (1.0 - ws_blend) * self.cfg.prior_scale * guide[:, :3]
                prior_th = (
                    (1.0 - ws_blend) * self.cfg.prior_scale * guide[:, 3:6]
                    + ws_blend * self._ws_th_bias
                )
                prior_ee = (
                    (1.0 - ws_blend) * self.cfg.prior_scale * guide[:, 6:14]
                    + ws_blend * self._ws_ee_bias
                )
                res_w = ((1.0 - ws_blend) * 0.25 + ws_blend * 1.00) * self.cfg.residual_scale
                u_task_base = (prior_base + res_w * self._raw_actions[:, :3]).clamp(-1.0, 1.0)
                u_task_th_dz = (
                    (1.0 - ws_b1) * guide[:, 3]
                    + 0.30
                    * (1.0 - 0.85 * ws_b1)
                    * self.cfg.residual_scale
                    * self._raw_actions[:, 3]
                ).clamp(-1.0, 1.0)
                u_task_th_pr = (
                    prior_th[:, 1:] + 0.65 * res_w * self._raw_actions[:, 4:6]
                ).clamp(-1.0, 1.0)
                u_task_th = torch.cat((u_task_th_dz[:, None], u_task_th_pr), dim=-1)
                u_task_ee = (prior_ee + res_w * self._raw_actions[:, 6:14]).clamp(-1.0, 1.0)

                if ego_cmd is not None and ego_mask is not None:
                    m_base = ego_mask[:, 0:1]
                    m_th = ego_mask[:, 1:2]
                    m_l = ego_mask[:, 2:3]
                    m_r = ego_mask[:, 3:4]
                    m_task = ego_mask[:, 4:5]

                    # Sparse HoloMotion default when m_task == 0 and an anchor bit is 0
                    u_sparse_base = 0.25 * self.cfg.residual_scale * self._raw_actions[:, :3]
                    u_sparse_th = 0.45 * self.cfg.residual_scale * self._raw_actions[:, 3:6]
                    u_sparse_l = 0.45 * self.cfg.residual_scale * self._raw_actions[:, 6:10]
                    u_sparse_r = 0.45 * self.cfg.residual_scale * self._raw_actions[:, 10:14]

                    u_base_free = m_task * u_task_base + (1.0 - m_task) * u_sparse_base
                    u_th_free = m_task * u_task_th + (1.0 - m_task) * u_sparse_th
                    u_l_free = m_task * u_task_ee[:, :4] + (1.0 - m_task) * u_sparse_l
                    u_r_free = m_task * u_task_ee[:, 4:] + (1.0 - m_task) * u_sparse_r

                    d_o1 = (bpose[:, :2] - state["obs1_xy"]).norm(dim=-1) - 0.40
                    d_o2 = (bpose[:, :2] - state["obs2_xy"]).norm(dim=-1) - 0.40
                    d_rail = (CORRIDOR_HALF_Y - 0.10) - (bpose[:, 1].abs() + 0.28)
                    min_clr = torch.minimum(torch.minimum(d_o1, d_o2), d_rail)
                    obs_gate = ((0.22 - min_clr) / 0.22).clamp(0.0, 1.0)[:, None]
                    f_ee = self._read_ee_contact_forces_body(byaw)
                    f_gate = (f_ee.norm(dim=-1).amax(dim=-1, keepdim=True) / 8.0).clamp(0.0, 1.0)
                    react_gate = torch.maximum(obs_gate, f_gate)
                    res_teleop = (0.06 + 0.24 * react_gate) * self.cfg.residual_scale
                    res_ego = (
                        m_task * (0.30 * self.cfg.residual_scale) + (1.0 - m_task) * res_teleop
                    )
                    u_base = m_base * (ego_cmd[:, :3] + res_ego * self._raw_actions[:, :3]) + (
                        1.0 - m_base
                    ) * u_base_free
                    u_th = m_th * (ego_cmd[:, 3:6] + res_ego * self._raw_actions[:, 3:6]) + (
                        1.0 - m_th
                    ) * u_th_free
                    # Automatic gantry crouch + pitch safety reflex near low overhead bridge
                    gantry_need = (
                        (bpose[:, 0] > oh_x - 0.85) & (bpose[:, 0] < oh_x + 0.24)
                    ).float()
                    safe_dz = torch.minimum(
                        u_th[:, 0], torch.where(gantry_need > 0.5, guide[:, 3], u_th[:, 0])
                    )
                    safe_pitch = torch.maximum(
                        u_th[:, 1], torch.where(gantry_need > 0.5, guide[:, 4], u_th[:, 1])
                    )
                    u_th = torch.cat((safe_dz[:, None], safe_pitch[:, None], u_th[:, 2:]), dim=-1)

                    u_l = m_l * (ego_cmd[:, 6:10] + res_ego * self._raw_actions[:, 6:10]) + (
                        1.0 - m_l
                    ) * u_l_free
                    u_r = m_r * (ego_cmd[:, 10:14] + res_ego * self._raw_actions[:, 10:14]) + (
                        1.0 - m_r
                    ) * u_r_free
                    u = torch.cat((u_base, u_th, u_l, u_r), dim=-1).clamp(-1.0, 1.0)
                    base_assist_mask = (1.0 - m_base[:, 0]) * m_task[:, 0]
                else:
                    u = torch.cat((u_task_base, u_task_th, u_task_ee), dim=-1).clamp(-1.0, 1.0)
        else:
            u = (self.cfg.residual_scale * self._raw_actions).clamp(-1.0, 1.0)

        overhead_reach_mask = (
            (1.0 - ego_mask[:, 4])
            if (ego_mask is not None)
            else torch.zeros_like(bpose[:, 0])
        )
        self._decode_wbc(u, q, byaw, fk, base_assist_mask, overhead_reach_mask=overhead_reach_mask)

        c, s = torch.cos(byaw), torch.sin(byaw)
        vx_w = c * self._prev_base_cmd[:, 0] - s * self._prev_base_cmd[:, 1]
        vy_w = s * self._prev_base_cmd[:, 0] + c * self._prev_base_cmd[:, 1]
        if state is not None:
            head_top_z = fk["head_col_body"][:, 2] + HEAD_RADIUS
            oh_z = state["oh_pose"][:, 3]
            gantry_block = (
                (bpose[:, 0] > oh_x - 0.76)
                & (bpose[:, 0] < oh_x + 0.22)
                & (head_top_z > oh_z - 0.025)
            )
            vx_w = torch.where(gantry_block & (vx_w > 0.0), 0.0, vx_w)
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
        self._prev_q_vel[ids] = 0.0
        self._applied_q_cmd[ids] = q[ids]
        self._prev_base_cmd[ids] = 0.0
        self._prev_base_acc[ids] = 0.0
        self._prev_thorax_u[ids] = 0.0
        self._prev_thorax_vel[ids] = 0.0
        self._prev_ee_u[ids] = 0.0
        self._prev_ee_vel[ids] = 0.0
        self._prev_crouch[ids] = 0.0
        self._prev_adm_b[ids] = 0.0
        self._applied_base_vel_w[ids] = 0.0
        self.latest_fk = self._kin.forward(q, include_bodies=True)
        rst_h = self._sc.clearances(q).min(dim=-1)
        self.latest_self_collision = {
            "min_clearance": rst_h.values.detach(),
            "worst_pair_idx": rst_h.indices.detach(),
            "cbf_active": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
            "cbf_delta_norm": torch.zeros(self.num_envs, device=self.device),
            "shield_triggered": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
            "min_path_clearance": rst_h.values.detach(),
        }
