"""Pure-NumPy TD-MPC + C1 spline MPPI inference and coupled 25-DoF DDS controller."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .control import LEAD_TIME
from .mbrl_env import (
    ACTION_DIM,
    BASE_ACCEL,
    BASE_ASSIST_FREEDOM,
    BASE_JERK,
    BASE_RADIUS,
    BASE_SMOOTH_ALPHA,
    BOX_Z,
    COM_HEIGHT,
    COM_WBC_GAIN,
    COM_WBC_WEIGHT,
    EPISODE,
    GRAVITY,
    HAND_OFFSET,
    HAND_RADIUS,
    HEAD_COL_OFFSET,
    HEAD_RADIUS,
    JOINT_SCALE,
    JOINT_SMOOTH_ALPHA,
    MAX_CROUCH,
    MAX_CROUCH_ACC,
    MAX_CROUCH_VEL,
    MBRL_JOINT_RATE,
    OBS_DIM,
    OBS_RADIUS,
    OMEGA_BASE,
    OMEGA_CROUCH,
    OVERHEAD_HALF_X,
    OVERHEAD_HALF_Y,
    STANDING_TOP_Z,
    WAIST_FREEDOM_VEC,
    WBC_PROFILE,
    wrap_angle_np,
)
from .model import BASE_RATE, DT, JOINTS, LunaModel
from .tdmpc import RESIDUAL_SCALES, TDMPC_FORMAT


def _rotation_error_np(goal: np.ndarray, actual: np.ndarray) -> np.ndarray:
    rel = goal @ actual.swapaxes(-1, -2)
    skew = 0.5 * (rel - rel.swapaxes(-1, -2))
    return skew[..., (2, 0, 1), (1, 2, 0)]


def _overhead_clearance_np(obs: np.ndarray) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    is_g = obs[:, 76] > 0.5
    rel_x = np.float32(0.05) - obs[:, 70]
    rel_y = -obs[:, 71]
    sin_oh = obs[:, 72]
    cos_oh = obs[:, 73] + np.float32(1.0)
    lx = cos_oh * rel_x + sin_oh * rel_y
    ly = -sin_oh * rel_x + cos_oh * rel_y
    dx_oh = np.abs(lx) - np.float32(OVERHEAD_HALF_X + HEAD_RADIUS)
    dy_oh = np.abs(ly) - np.float32(OVERHEAD_HALF_Y + HEAD_RADIUS)
    c_head_z = (obs[:, 75] - obs[:, 74]) * np.float32(0.25)
    oh_collided = is_g & (dx_oh <= 0.0) & (dy_oh <= 0.0) & (c_head_z <= 0.0)
    oh_gate = (
        is_g.astype(np.float32)
        * np.clip((np.float32(0.52) - dx_oh) / np.float32(0.40), 0.0, 1.0)
        * (dy_oh < 0.0).astype(np.float32)
    )
    return is_g, dx_oh, dy_oh, c_head_z, oh_collided, oh_gate


def _analytical_step_reward_np(
    obs: np.ndarray,
    action: np.ndarray,
    next_obs: np.ndarray,
    home_hands: np.ndarray,
    prev_action: np.ndarray | None = None,
    prev2_action: np.ndarray | None = None,
) -> np.ndarray:
    """NumPy equivalent of mbrl_env.analytical_step_reward_torch."""
    p_act = action if prev_action is None else prev_action
    p2_act = p_act if prev2_action is None else prev2_action
    prev_d_nav = np.linalg.norm(obs[:, 53:55], axis=-1)
    prev_d_box = np.linalg.norm(obs[:, 58:60] - obs[:, 53:55], axis=-1)
    prev_dist = np.where(obs[:, 66] > 0.5, prev_d_box, prev_d_nav)

    q_norm = next_obs[:, :22]
    qd_norm = next_obs[:, 22:44]
    twist_norm = next_obs[:, 44:47]
    hands_body = next_obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + home_hands[None]
    goal_rel = next_obs[:, 53:56]
    obs_rel = next_obs[:, 56:58]
    box_rel = next_obs[:, 58:64]
    is_push = next_obs[:, 66]
    obs2_rel = next_obs[:, 68:70]

    is_g, _, _, c_head_z, oh_collided, oh_gate = _overhead_clearance_np(next_obs)

    d_nav = np.linalg.norm(goal_rel[:, :2], axis=-1)
    dyaw_nav = np.abs(goal_rel[:, 2])
    d_box = np.linalg.norm(box_rel[:, :2] - goal_rel[:, :2], axis=-1)
    task_dist = np.where(is_push > 0.5, d_box, d_nav)
    progress = np.clip((prev_dist - task_dist) / DT, -0.6, 0.6)

    sin_b = box_rel[:, 2]
    cos_b = box_rel[:, 3] + 1.0
    fwd_b = np.stack((cos_b, sin_b), axis=-1)
    lat_b = np.stack((-sin_b, cos_b), axis=-1)
    rear_center = box_rel[:, :2] - 0.16 * fwd_b
    pt_left = rear_center + 0.13 * lat_b
    pt_right = rear_center - 0.13 * lat_b
    d_engage = 0.5 * (
        np.linalg.norm(hands_body[:, 0, :2] - pt_left, axis=-1)
        + np.linalg.norm(hands_body[:, 1, :2] - pt_right, axis=-1)
    ) + 0.5 * (np.abs(hands_body[:, 0, 2] - BOX_Z) + np.abs(hands_body[:, 1, 2] - BOX_Z))

    c_base1 = np.linalg.norm(obs_rel, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
    c_hand1 = (
        np.min(np.linalg.norm(hands_body[:, :, :2] - obs_rel[:, None, :], axis=-1), axis=-1)
        - (HAND_RADIUS + OBS_RADIUS)
    )
    c_base2 = np.where(is_g, np.linalg.norm(obs2_rel, axis=-1) - (BASE_RADIUS + OBS_RADIUS), 99.0)
    c_hand2 = np.where(
        is_g,
        np.min(np.linalg.norm(hands_body[:, :, :2] - obs2_rel[:, None, :], axis=-1), axis=-1)
        - (HAND_RADIUS + OBS_RADIUS),
        99.0,
    )
    c_base = np.minimum(c_base1, c_base2)
    c_hand = np.minimum(c_hand1, c_hand2)
    collided = (c_base <= 0.0) | (c_hand <= 0.0) | oh_collided

    use_obs2 = is_g & (obs_rel[:, 0] < -0.06)
    active_obs = np.where(use_obs2[:, None], obs2_rel, obs_rel)
    c_active = np.where(use_obs2, c_base2, c_base1)
    c_hand_act = np.where(use_obs2, c_hand2, c_hand1)
    tri = (obs2_rel[:, 0] - obs_rel[:, 0]) * (goal_rel[:, 1] - obs_rel[:, 1]) - (
        obs2_rel[:, 1] - obs_rel[:, 1]
    ) * (goal_rel[:, 0] - obs_rel[:, 0])
    side_nav = np.where(
        goal_rel[:, 0] * obs_rel[:, 1] - goal_rel[:, 1] * obs_rel[:, 0] >= 0.0, -1.0, 1.0
    )
    side_g1 = np.where(tri >= 0.0, -1.0, 1.0)
    pass_side = np.where(is_g, np.where(use_obs2, -side_g1, side_g1), side_nav)
    blocking = (
        (active_obs[:, 0] > -0.06)
        & (active_obs[:, 0] < goal_rel[:, 0] - 0.08)
        & ((c_active < 0.40) | (c_hand_act < 0.30))
    ).astype(np.float32)
    tuck_x = -0.5 * (np.minimum(action[:, 3], 0.0) + np.minimum(action[:, 6], 0.0))
    tuck_y = 0.5 * (-np.minimum(action[:, 4], 0.0) + np.maximum(action[:, 7], 0.0))
    tuck_bonus = 0.65 * tuck_x + 0.35 * tuck_y
    bypass_bonus = blocking * (0.65 * pass_side * action[:, 1] + 0.55 * tuck_bonus)

    duck_align = 0.55 * oh_gate * np.clip((c_head_z + 0.16) / 0.24, 0.0, 1.0)
    crouch_posture_pen = 0.20 * (1.0 - oh_gate) * (
        next_obs[:, 75] ** 2 + np.maximum(0.0, action[:, 9]) ** 2
    )

    base_r = BASE_RATE.astype(np.float32)
    v_speed = np.linalg.norm(twist_norm[:, :2] * base_r[None, :2], axis=-1)
    wz_abs = np.abs(twist_norm[:, 2] * base_r[2])
    qd_rms = np.sqrt(np.mean(qd_norm**2, axis=-1))
    settle_idle = np.exp(-4.5 * (v_speed + 0.4 * wz_abs + 0.3 * qd_rms))

    in_goal_nav = ((d_nav <= 0.12) & (dyaw_nav <= 0.22)).astype(np.float32)
    nav_rew = (
        -1.60 * d_nav
        + 2.40 * np.exp(-3.5 * d_nav)
        + 2.00 * np.exp(-12.0 * d_nav)
        - 1.80 * dyaw_nav
        + 1.20 * np.exp(-6.0 * dyaw_nav)
        + 3.60 * progress
        + bypass_bonus
        + duck_align
        - crouch_posture_pen
        + in_goal_nav * (2.50 + 0.75 * settle_idle)
        + 0.08 * np.exp(-1.8 * np.linalg.norm(q_norm, axis=-1) / np.sqrt(22.0))
    )

    in_goal_push = (d_box <= 0.12).astype(np.float32)
    need_push = np.clip((d_box - 0.06) / 0.10, 0.0, 1.0)
    push_vec = goal_rel[:, :2] - box_rel[:, :2]
    push_heading = np.arctan2(push_vec[:, 1], np.maximum(push_vec[:, 0], -1.0))
    heading_pen = need_push * np.abs(push_heading) * 0.25
    push_rew = (
        need_push * (0.85 * np.exp(-4.0 * d_engage) - 0.45 * d_engage)
        + 1.60 * np.exp(-2.5 * d_box)
        + 1.30 * np.exp(-9.0 * d_box)
        + 3.8 * progress
        + in_goal_push * (1.80 + 0.75 * settle_idle)
        - heading_pen
        - crouch_posture_pen
    )

    obs_pen = (
        2.4 * (np.maximum(0.0, 0.15 - c_base) / 0.15) ** 2
        + 2.4 * (np.maximum(0.0, 0.18 - c_hand) / 0.18) ** 2
        + 2.8 * oh_gate * (np.maximum(0.0, 0.08 - c_head_z) / 0.08) ** 2
        + 2.5 * collided.astype(np.float32)
    )

    v_prev = obs[:, 44:47] * base_r[None]
    v_next = twist_norm * base_r[None]
    a_lin = (v_next[:, :2] - v_prev[:, :2]) / np.float32(DT)
    wz = v_next[:, 2]
    a_cent = np.stack((-wz * v_next[:, 1], wz * v_next[:, 0]), axis=-1)
    a_inert = a_lin + a_cent
    yaw_acc = np.abs(wz - v_prev[:, 2]) / np.float32(DT)

    com_xy_shift = next_obs[:, 64:66] * np.float32(0.1)
    com_shift_m = np.linalg.norm(com_xy_shift, axis=-1)
    zmp_xy = com_xy_shift - np.float32(COM_HEIGHT / GRAVITY) * a_inert
    zmp_shift_m = np.linalg.norm(zmp_xy, axis=-1)

    surrogate_power = (
        0.05 * np.sum(twist_norm**2, axis=-1)
        + 0.04 * np.mean(qd_norm**2, axis=-1)
        + 0.08 * np.mean(qd_norm[:, :6] ** 2, axis=-1)
        + 0.03 * np.mean(q_norm[:, :6] ** 2, axis=-1)
        + 0.02 * np.mean(action**2, axis=-1)
        + 0.025 * (next_obs[:, 75] ** 2)
    )
    slew_cost = (
        0.22 * np.sum((action[:, :3] - p_act[:, :3]) ** 2, axis=-1)
        + 0.07 * np.mean((action[:, 3:] - p_act[:, 3:]) ** 2, axis=-1)
    )
    jerk_cost = (
        0.20 * np.sum((action[:, :3] - 2.0 * p_act[:, :3] + p2_act[:, :3]) ** 2, axis=-1)
        + 0.08 * np.mean((action[:, 3:] - 2.0 * p_act[:, 3:] + p2_act[:, 3:]) ** 2, axis=-1)
    )
    roll_pen = 0.25 * (q_norm[:, 0] ** 2 + q_norm[:, 4] ** 2)
    instability_cost = (
        0.15 * (com_shift_m / 0.030) ** 2
        + 0.55 * np.minimum(2.0, np.maximum(0.0, com_shift_m - 0.028) / 0.025) ** 2
        + 0.15 * (zmp_shift_m / 0.040) ** 2
        + 0.55 * np.minimum(2.0, np.maximum(0.0, zmp_shift_m - 0.035) / 0.030) ** 2
        + 0.10 * np.sum(a_inert**2, axis=-1)
        + 0.14 * np.linalg.norm(v_next[:, :2], axis=-1) * np.abs(wz)
        + 0.025 * (yaw_acc**2)
        + roll_pen
        + surrogate_power
        + slew_cost
        + jerk_cost
    )
    est_watts = (
        8.0 * np.sum(twist_norm**2, axis=-1)
        + 12.0 * np.mean(qd_norm**2, axis=-1)
        + 6.0 * np.mean(action**2, axis=-1)
        + 6.5 * (next_obs[:, 75] ** 2)
    )
    power_pen = 0.004 * np.minimum(est_watts, 80.0)
    return (
        np.where(is_push > 0.5, push_rew, nav_rew) - obs_pen - instability_cost - power_pen
    ).astype(np.float32)


def _ln_mlp_np(x: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Forward pass through Linear -> LayerNorm -> ELU -> Linear -> LayerNorm -> ELU -> Linear."""
    w0, b0 = layers[0]
    ln0_w, ln0_b = layers[1]
    w1, b1 = layers[2]
    ln1_w, ln1_b = layers[3]
    w2, b2 = layers[4]

    h = x @ w0.T + b0
    mean = h.mean(axis=-1, keepdims=True)
    var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
    h = (h - mean) / np.sqrt(var + 1e-5) * ln0_w + ln0_b
    h = np.where(h >= 0.0, h, np.expm1(np.minimum(h, 0.0)))

    h = h @ w1.T + b1
    mean = h.mean(axis=-1, keepdims=True)
    var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
    h = (h - mean) / np.sqrt(var + 1e-5) * ln1_w + ln1_b
    h = np.where(h >= 0.0, h, np.expm1(np.minimum(h, 0.0)))
    return h @ w2.T + b2


def _se2_advect_np(xy: np.ndarray, dx: np.ndarray, dy: np.ndarray, dyaw: np.ndarray) -> np.ndarray:
    rx = xy[..., 0] - dx
    ry = xy[..., 1] - dy
    c, s = np.cos(dyaw), np.sin(dyaw)
    return np.stack((c * rx + s * ry, -s * rx + c * ry), axis=-1)


def _rotate_xy_np(xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    x, y = xy[..., 0], xy[..., 1]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * x - s * y, s * x + c * y), axis=-1)


def _interpolate_knots_np(knots: np.ndarray, horizon: int) -> np.ndarray:
    num_knots = knots.shape[-2]
    if num_knots == 1:
        return np.broadcast_to(knots, (*knots.shape[:-2], horizon, knots.shape[-1])).copy()
    pos = np.linspace(0.0, float(num_knots - 1), horizon, dtype=np.float32)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, num_knots - 2)
    u = (pos - i0).reshape(*([1] * (knots.ndim - 2)), horizon, 1).astype(np.float32)
    im1 = np.maximum(0, i0 - 1)
    i1 = i0 + 1
    ip2 = np.minimum(num_knots - 1, i0 + 2)
    pm1 = np.take(knots, im1, axis=-2)
    p0 = np.take(knots, i0, axis=-2)
    p1 = np.take(knots, i1, axis=-2)
    p2 = np.take(knots, ip2, axis=-2)
    u2 = u * u
    u3 = u2 * u
    poly = np.float32(0.5) * (
        np.float32(2.0) * p0
        + (-pm1 + p1) * u
        + (np.float32(2.0) * pm1 - np.float32(5.0) * p0 + np.float32(4.0) * p1 - p2) * u2
        + (-pm1 + np.float32(3.0) * p0 - np.float32(3.0) * p1 + p2) * u3
    )
    return np.clip(poly, -1.0, 1.0)


def _coupled_base_assist_prior_np(
    obs: np.ndarray,
    action: np.ndarray,
    home_hands: np.ndarray,
    base_rate: np.ndarray,
) -> np.ndarray:
    hands_body = obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + home_hands[None]
    u_hands = np.clip(action[:, 3:9], -1.0, 1.0).reshape(-1, 2, 3)
    goal_offset = u_hands * HAND_OFFSET[None, None]
    mean_off_x = 0.5 * (goal_offset[:, 0, 0] + goal_offset[:, 1, 0])
    mean_off_y = 0.5 * (goal_offset[:, 0, 1] + goal_offset[:, 1, 1])
    rx = np.maximum(0.0, mean_off_x - 0.04)
    ry = np.maximum(0.0, np.abs(mean_off_y) - 0.04) * (mean_off_x > -0.02).astype(np.float32)
    reach_mag = np.maximum(0.0, np.sqrt(rx**2 + ry**2 + 1e-12) - 1e-6)
    assist_gate = np.clip(reach_mag / 0.08, 0.0, 1.0)
    goal_hands = home_hands[None] + goal_offset
    xyz_err = goal_hands - hands_body
    avg_xy = 0.5 * (xyz_err[:, 0, :2] + xyz_err[:, 1, :2])
    yaw_hint = 0.65 * (xyz_err[:, 0, 1] + xyz_err[:, 1, 1]) - 0.50 * (
        xyz_err[:, 0, 0] - xyz_err[:, 1, 0]
    )
    assist_phys = (
        np.stack((0.72 * avg_xy[:, 0], 0.72 * avg_xy[:, 1], 0.35 * yaw_hint), axis=-1)
        * assist_gate[:, None]
    )
    return np.clip(assist_phys / base_rate[None], -0.65, 0.65).astype(np.float32)


class TdMpcPolicy:
    """Dependency-light NumPy TD-MPC + C1 spline MPPI policy with coupled 25-DoF WBC."""

    def __init__(self, checkpoint: Path, model: LunaModel):
        with np.load(checkpoint, allow_pickle=False) as data:
            if (
                data["format"].item() != TDMPC_FORMAT
                or data["urdf_sha256"].item() != model.fingerprint
                or tuple(data["joints"].tolist()) != JOINTS
            ):
                raise ValueError("TD-MPC checkpoint format, URDF hash or joint order mismatch")
            self.home = np.asarray(data["home"], dtype=np.float32)
            self.home_hands = np.asarray(data["home_hands"], dtype=np.float32)
            self.sim_steps = int(data["sim_steps"])
            self.dyn_1 = self._read_mlp(data, "world.dyn_1")
            self.dyn_2 = self._read_mlp(data, "world.dyn_2")
            self.reward_head = self._read_mlp(data, "world.reward_head")
            self.q1 = self._read_mlp(data, "critic.q1")
            self.q2 = self._read_mlp(data, "critic.q2")
            self.policy = self._read_mlp(data, "policy.net")

        bounds_norm = (model.bounds - self.home[:, None]) / JOINT_SCALE
        self.q_norm_low = bounds_norm[:, 0].astype(np.float32)
        self.q_norm_high = bounds_norm[:, 1].astype(np.float32)
        self.res_scales = np.concatenate(
            [np.full(count, value, dtype=np.float32) for count, value in RESIDUAL_SCALES]
        )
        self.joint_rate = MBRL_JOINT_RATE.astype(np.float32)
        self.base_rate = BASE_RATE.astype(np.float32)
        self.home_com = model.center_of_mass(self.home.astype(np.float64))[0][:2]
        self.home_rots = model.kinematics(self.home[None].astype(np.float64))[1][0]
        self._head_id = model.model.body("Head_J2_Link").id
        w = WBC_PROFILE.rotation_weight
        self._weights_ext = np.array([1, 1, 1, w, w, w] * 2 + [COM_WBC_WEIGHT, COM_WBC_WEIGHT])
        self._freedom_ext = np.array(
            list(BASE_ASSIST_FREEDOM) + list(WAIST_FREEDOM_VEC) + [1.0] * 14 + [0.0] * 2
        )
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._prev2_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._prev_base_cmd = np.zeros(3, dtype=np.float64)
        self._prev_base_acc = np.zeros(3, dtype=np.float64)
        self._prev_crouch = 0.0
        self._prev_crouch_vel = 0.0
        self._prev_q_cmd = self.home.astype(np.float64).copy()

    def reset_state(
        self, q: np.ndarray | None = None, base_vel: np.ndarray | None = None
    ) -> None:
        self._prev_action.fill(0.0)
        self._prev2_action.fill(0.0)
        self._prev_base_cmd = (
            np.zeros(3, dtype=np.float64)
            if base_vel is None
            else np.asarray(base_vel, dtype=np.float64).copy()
        )
        self._prev_base_acc.fill(0.0)
        self._prev_crouch = 0.0
        self._prev_crouch_vel = 0.0
        self._prev_q_cmd = (
            self.home.astype(np.float64).copy()
            if q is None
            else np.asarray(q, dtype=np.float64).copy()
        )

    @staticmethod
    def _read_mlp(data, prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
        layers = []
        for idx in (0, 1, 3, 4, 6):
            w = np.asarray(data[f"{prefix}.{idx}.weight"], dtype=np.float32)
            b = np.asarray(data[f"{prefix}.{idx}.bias"], dtype=np.float32)
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError(f"non-finite TD-MPC weight in {prefix}.{idx}")
            layers.append((w, b))
        return layers

    def act_prior(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None]
        raw = _ln_mlp_np(x, self.policy)
        mean = raw[:, :ACTION_DIM]
        out = np.tanh(mean)
        return out[0] if single else out

    def q_min(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        u = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        inp = np.concatenate((x, u), axis=-1)
        v1 = _ln_mlp_np(inp, self.q1).squeeze(-1)
        v2 = _ln_mlp_np(inp, self.q2).squeeze(-1)
        return np.minimum(v1, v2)

    def _compose(self, obs: np.ndarray, act: np.ndarray, raw_res: np.ndarray) -> np.ndarray:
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
        is_gauntlet = obs[:, 76:77]

        u_base = act[:, :3]
        assist = _coupled_base_assist_prior_np(obs, act, self.home_hands, self.base_rate)
        u_eff = np.clip(u_base + assist, -1.0, 1.0)
        next_twist = (
            np.float32(1.0 - BASE_SMOOTH_ALPHA) * twist_norm
            + np.float32(BASE_SMOOTH_ALPHA) * u_eff
        )
        v_mid = 0.5 * (twist_norm + next_twist) * self.base_rate
        dxy = v_mid[:, :2] * DT
        dyaw = v_mid[:, 2] * DT

        next_qd = 0.65 * qd_norm
        next_q = q_norm + 0.5 * (qd_norm + next_qd) * (self.joint_rate * DT / JOINT_SCALE)
        u_hands = act[:, 3:9].reshape(-1, 2, 3)
        target_hands_rel = (u_hands * HAND_OFFSET[None, None] * 2.0).reshape(-1, 6)
        next_hands = hands_rel + 0.35 * (target_hands_rel - hands_rel)
        next_goal_xy = _se2_advect_np(goal_rel[:, :2], dxy[:, 0], dxy[:, 1], dyaw)
        next_goal_yaw = wrap_angle_np(goal_rel[:, 2] - dyaw)
        next_goal = np.concatenate((next_goal_xy, next_goal_yaw[:, None]), axis=-1)
        next_obs_xy = _se2_advect_np(obs_rel, dxy[:, 0], dxy[:, 1], dyaw)

        next_obs2_xy = is_gauntlet * _se2_advect_np(obs2_rel, dxy[:, 0], dxy[:, 1], dyaw)
        next_oh_xy = is_gauntlet * _se2_advect_np(oh_rel_xy, dxy[:, 0], dxy[:, 1], dyaw)
        oh_yaw_prior = np.arctan2(oh_rot[:, 0], oh_rot[:, 1] + 1.0) - dyaw
        next_oh_rot = is_gauntlet * np.stack(
            (np.sin(oh_yaw_prior), np.cos(oh_yaw_prior) - 1.0), axis=-1
        )
        target_drop = np.float32(1.0896) * np.clip(act[:, 9:10], 0.0, 1.0)
        prior_drop = head_drop + np.float32(0.30) * (target_drop - head_drop)

        box_v_b = box_rel[:, 4:6]
        box_pos_old = box_rel[:, :2] + 0.85 * DT * box_v_b
        next_box_xy = _se2_advect_np(box_pos_old, dxy[:, 0], dxy[:, 1], dyaw)
        next_box_v = _rotate_xy_np(0.72 * box_v_b, -dyaw)
        box_yaw_prior = np.arctan2(box_rel[:, 2], box_rel[:, 3] + 1.0) - dyaw

        is_push = flags[:, 0:1]
        next_flags = np.concatenate(
            (is_push, np.clip(flags[:, 1:2] - 1.0 / float(EPISODE), 0.0, 1.0)), axis=-1
        )

        res = self.res_scales * np.tanh(raw_res)
        splits = np.cumsum([22, 22, 3, 6, 2, 1, 2, 2])
        dq, dqd, dtwist, dhands, dbox_xy, dbox_yaw, dbox_v, dcom, ddrop = np.split(
            res, splits, axis=-1
        )
        q_next = np.clip(next_q + dq, self.q_norm_low, self.q_norm_high)
        qd_next = np.clip(next_qd + dqd, -6.0, 6.0)
        twist_next = np.clip(next_twist + dtwist, -6.0, 6.0)
        hands_next = np.clip(next_hands + dhands, -6.0, 6.0)
        com_next = np.clip(np.float32(0.85) * com_rel + dcom, -6.0, 6.0)
        head_drop_next = np.clip(prior_drop + ddrop, 0.0, 1.30)

        box_xy = next_box_xy + dbox_xy
        box_yaw = wrap_angle_np(box_yaw_prior + dbox_yaw[:, 0])
        box_v = next_box_v + dbox_v
        next_box_rel = is_push * np.concatenate(
            (
                box_xy,
                np.sin(box_yaw)[:, None],
                (np.cos(box_yaw) - 1.0)[:, None],
                box_v,
            ),
            axis=-1,
        )
        out = np.concatenate(
            (
                q_next,
                qd_next,
                twist_next,
                hands_next,
                next_goal,
                next_obs_xy,
                next_box_rel,
                com_next,
                next_flags,
                next_obs2_xy,
                next_oh_xy,
                next_oh_rot,
                oh_z_ref,
                head_drop_next,
                is_gauntlet,
            ),
            axis=-1,
        )
        return np.clip(out, -6.0, 6.0).astype(np.float32)

    def world_step(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        prev_action: np.ndarray | None = None,
        prev2_action: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(obs, dtype=np.float32)
        u = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        single = x.ndim == 1
        if single:
            x, u = x[None], u[None]
        p_u = None
        if prev_action is not None:
            p_u = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
            if single and p_u.ndim == 1:
                p_u = p_u[None]
        p2_u = None
        if prev2_action is not None:
            p2_u = np.clip(np.asarray(prev2_action, dtype=np.float32), -1.0, 1.0)
            if single and p2_u.ndim == 1:
                p2_u = p2_u[None]
        inp = np.concatenate((x, u), axis=-1)
        d1 = _ln_mlp_np(inp, self.dyn_1)
        d2 = _ln_mlp_np(inp, self.dyn_2)
        s1 = self._compose(x, u, d1)
        s2 = self._compose(x, u, d2)
        s_mean = self._compose(x, u, 0.5 * (d1 + d2))
        base_rew = _analytical_step_reward_np(
            x, u, s_mean, self.home_hands, prev_action=p_u, prev2_action=p2_u
        )
        rew_inp = np.concatenate((x, u, s_mean), axis=-1)
        rew_res = 0.30 * np.tanh(_ln_mlp_np(rew_inp, self.reward_head).squeeze(-1))
        rew = base_rew + rew_res
        disagreement = np.linalg.norm(s1 - s2, axis=-1)
        if single:
            return s_mean[0], rew[0], disagreement[0]
        return s_mean, rew, disagreement

    def _safety_barrier(self, obs: np.ndarray) -> np.ndarray:
        hands_rel = obs[:, 47:53].reshape(-1, 2, 3) * 0.5 + self.home_hands[None]
        obs1_rel = obs[:, 56:58]
        obs2_rel = obs[:, 68:70]
        is_g, _, _, c_head_z, oh_collided, oh_gate = _overhead_clearance_np(obs)

        c_base1 = np.linalg.norm(obs1_rel, axis=-1) - (BASE_RADIUS + OBS_RADIUS)
        c_hand1 = np.min(
            np.linalg.norm(hands_rel[:, :, :2] - obs1_rel[:, None, :], axis=-1), axis=-1
        ) - (HAND_RADIUS + OBS_RADIUS)
        c_base2 = np.where(
            is_g, np.linalg.norm(obs2_rel, axis=-1) - (BASE_RADIUS + OBS_RADIUS), 99.0
        )
        c_hand2 = np.where(
            is_g,
            np.min(np.linalg.norm(hands_rel[:, :, :2] - obs2_rel[:, None, :], axis=-1), axis=-1)
            - (HAND_RADIUS + OBS_RADIUS),
            99.0,
        )
        c_base = np.minimum(c_base1, c_base2)
        c_hand = np.minimum(c_hand1, c_hand2)
        collided = (c_base <= 0.0) | (c_hand <= 0.0) | oh_collided
        return (
            2.0 * (np.maximum(0.0, 0.12 - c_base) / 0.12) ** 2
            + 2.4 * (np.maximum(0.0, 0.18 - c_hand) / 0.18) ** 2
            + 2.4 * oh_gate * (np.maximum(0.0, 0.07 - c_head_z) / 0.07) ** 2
            + 2.5 * oh_collided.astype(np.float32)
            + 2.0 * collided.astype(np.float32)
        )

    def _eval_sequences(
        self,
        obs: np.ndarray,
        sequences: np.ndarray,
        *,
        prev_action: np.ndarray | None = None,
        prev2_action: np.ndarray | None = None,
        uncertainty_weight: float = 0.06,
        safety_weight: float = 0.55,
        gamma: float = 0.98,
    ) -> np.ndarray:
        bsz, cand, horizon, _ = sequences.shape
        state = (
            np.broadcast_to(obs[:, None, :], (bsz, cand, OBS_DIM))
            .reshape(bsz * cand, OBS_DIM)
            .copy()
        )
        base_prev = (
            np.zeros((bsz, ACTION_DIM), dtype=np.float32)
            if prev_action is None
            else np.asarray(prev_action, dtype=np.float32)
        )
        base_prev2 = (
            np.zeros((bsz, ACTION_DIM), dtype=np.float32)
            if prev2_action is None
            else np.asarray(prev2_action, dtype=np.float32)
        )
        u_prev = (
            np.broadcast_to(base_prev[:, None, :], (bsz, cand, ACTION_DIM))
            .reshape(bsz * cand, ACTION_DIM)
            .copy()
        )
        u_prev2 = (
            np.broadcast_to(base_prev2[:, None, :], (bsz, cand, ACTION_DIM))
            .reshape(bsz * cand, ACTION_DIM)
            .copy()
        )
        total = np.zeros(bsz * cand, dtype=np.float32)
        discount = 1.0
        for h in range(horizon):
            u = sequences[:, :, h, :].reshape(bsz * cand, ACTION_DIM)
            s_next, pred_r, disagreement = self.world_step(
                state, u, prev_action=u_prev, prev2_action=u_prev2
            )
            step_val = pred_r - uncertainty_weight * disagreement
            if safety_weight > 0.0:
                step_val = step_val - safety_weight * self._safety_barrier(s_next)
            total += discount * step_val
            state = s_next
            u_prev2 = u_prev
            u_prev = u
            discount *= gamma
        terminal_u = self.act_prior(state)
        alive = (state[:, 67] > 1e-6).astype(np.float32)
        total += discount * alive * self.q_min(state, terminal_u)
        return total.reshape(bsz, cand)

    def act_mppi(
        self,
        obs: np.ndarray,
        *,
        candidates: int = 128,
        horizon: int = 30,
        knots: int = 6,
        iterations: int = 3,
        temperature: float = 0.15,
        prev_action: np.ndarray | None = None,
        prev2_action: np.ndarray | None = None,
        init_knots: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        seed: int = 680,
    ) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None]
        bsz = len(x)
        rng = np.random.default_rng(seed)
        mean_knots = (
            np.zeros((bsz, knots, ACTION_DIM), dtype=np.float32)
            if init_knots is None
            else np.asarray(init_knots, dtype=np.float32).copy()
        )
        base_prev = (
            np.zeros((bsz, ACTION_DIM), dtype=np.float32)
            if prev_action is None
            else np.asarray(prev_action, dtype=np.float32)
        )
        if base_prev.ndim == 1:
            base_prev = base_prev[None]
        base_prev2 = (
            np.zeros((bsz, ACTION_DIM), dtype=np.float32)
            if prev2_action is None
            else np.asarray(prev2_action, dtype=np.float32)
        )
        if base_prev2.ndim == 1:
            base_prev2 = base_prev2[None]
        std = np.full((bsz, knots, ACTION_DIM), 0.35, dtype=np.float32)
        knot_scale = np.linspace(0.45, 1.15, knots, dtype=np.float32).reshape(1, 1, knots, 1)
        arm_scale = np.where(
            x[:, 66] >= 0.5,
            np.float32(1.0),
            np.where(x[:, 76] >= 0.5, np.float32(0.65), np.float32(0.40)),
        ).reshape(bsz, 1, 1, 1)
        crouch_scale = np.where(x[:, 76] < 0.5, np.float32(0.25), np.float32(1.0)).reshape(
            bsz, 1, 1
        )
        prev_mean_knots = mean_knots.copy()

        for it in range(iterations):
            num_rand = candidates - 1
            if noise is not None and it == 0:
                eps = np.asarray(noise, dtype=np.float32).copy()
            else:
                eps = rng.standard_normal((bsz, num_rand, knots, ACTION_DIM)).astype(np.float32)
            eps[:, :, :, 3:9] *= arm_scale
            eps[:, :, :, 9] *= crouch_scale
            rand_knots = np.clip(mean_knots[:, None] + std[:, None] * knot_scale * eps, -1.0, 1.0)
            cand_knots = np.concatenate((mean_knots[:, None], rand_knots), axis=1)
            seq = _interpolate_knots_np(cand_knots, horizon)
            returns = self._eval_sequences(
                x, seq, prev_action=base_prev, prev2_action=base_prev2
            )
            g_max = returns.max(axis=1, keepdims=True)
            exp_r = np.exp((returns - g_max) / max(temperature, 1e-4))
            weights = exp_r / exp_r.sum(axis=1, keepdims=True)
            w_exp = weights[:, :, None, None]
            mean_k = np.clip((w_exp * cand_knots).sum(axis=1), -1.0, 1.0)
            if knots >= 2:
                smoothed = mean_k.copy()
                smoothed[:, 0] = (
                    np.float32(0.30) * base_prev
                    + np.float32(0.55) * mean_k[:, 0]
                    + np.float32(0.15) * mean_k[:, 1]
                )
                if knots >= 3:
                    smoothed[:, 1:-1] = (
                        0.12 * mean_k[:, :-2] + 0.76 * mean_k[:, 1:-1] + 0.12 * mean_k[:, 2:]
                    )
                mean_k = np.clip(smoothed, -1.0, 1.0)
            mean_knots = np.clip(
                np.float32(0.25) * prev_mean_knots + np.float32(0.75) * mean_k, -1.0, 1.0
            )
            prev_mean_knots = mean_knots.copy()
            var = (w_exp * (cand_knots - mean_knots[:, None]) ** 2).sum(axis=1)
            std = np.clip(np.sqrt(var), 0.06, 0.50)

        out = mean_knots[:, 0, :]
        return out[0] if single else out

    def targets(
        self,
        model: LunaModel,
        q: np.ndarray,
        qd: np.ndarray,
        base_vel: np.ndarray,
        goal_rel: np.ndarray,
        obs_rel: np.ndarray,
        box_rel: np.ndarray,
        is_push: float,
        phase_rem: float,
        bounds: np.ndarray,
        base_cap: np.ndarray,
        joint_rate: np.ndarray,
        *,
        use_mppi: bool = True,
        obs2_rel: np.ndarray | None = None,
        oh_rel_xy: np.ndarray | None = None,
        oh_yaw_rel: float = 0.0,
        oh_z_bottom: float = 3.0,
        is_gauntlet: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert state and local task context into smooth 25-DoF DDS targets."""
        q_arr = np.asarray(q, dtype=np.float64)
        qd_arr = np.asarray(qd, dtype=np.float64)
        base_arr = np.asarray(base_vel, dtype=np.float64)
        hands, rots, jac_joints = model.kinematics(q_arr[None])
        head_c = (
            model.data.xpos[self._head_id]
            + model.data.xmat[self._head_id].reshape(3, 3)
            @ np.asarray(HEAD_COL_OFFSET, dtype=np.float64)
        )
        head_top_z = float(head_c[2] + HEAD_RADIUS)
        com_xyz, jac_com = model.center_of_mass(q_arr)

        g_flag = float(is_gauntlet)
        o2 = np.zeros(2, dtype=np.float64) if obs2_rel is None else np.asarray(
            obs2_rel, dtype=np.float64
        ).reshape(2)
        oh_xy = np.zeros(2, dtype=np.float64) if oh_rel_xy is None else np.asarray(
            oh_rel_xy, dtype=np.float64
        ).reshape(2)
        oh_rot = g_flag * np.array(
            [np.sin(oh_yaw_rel), np.cos(oh_yaw_rel) - 1.0], dtype=np.float64
        )
        oh_z_ref = g_flag * ((STANDING_TOP_Z - float(oh_z_bottom)) * 4.0)
        head_drop_norm = (STANDING_TOP_Z - head_top_z) * 4.0

        obs = np.concatenate(
            (
                (q_arr - self.home) / JOINT_SCALE,
                qd_arr / MBRL_JOINT_RATE,
                base_arr / BASE_RATE,
                ((hands[0] - self.home_hands) * 2.0).reshape(6),
                np.asarray(goal_rel, dtype=np.float64).reshape(3),
                np.asarray(obs_rel, dtype=np.float64).reshape(2),
                np.asarray(box_rel, dtype=np.float64).reshape(6) * float(is_push),
                (com_xyz[:2] - self.home_com) * 10.0,
                np.array([float(is_push), float(phase_rem)], dtype=np.float64),
                o2 * g_flag,
                oh_xy * g_flag,
                oh_rot,
                np.array([oh_z_ref, head_drop_norm, g_flag], dtype=np.float64),
            )
        ).astype(np.float32)
        obs = np.clip(obs, -6.0, 6.0)
        if use_mppi:
            u = self.act_mppi(
                obs,
                prev_action=self._prev_action[None],
                prev2_action=self._prev2_action[None],
            )
        else:
            u = self.act_prior(obs)
        u = np.clip(u, -1.0, 1.0)
        self._prev2_action = self._prev_action.copy()
        self._prev_action = u.copy()

        # 2nd-order critically-damped crouch filter & pantograph kinematics
        u_crouch = float(np.clip(u[9], 0.0, 1.0))
        acc_c = float(
            np.clip(
                (OMEGA_CROUCH**2) * (u_crouch - self._prev_crouch)
                - 2.0 * OMEGA_CROUCH * self._prev_crouch_vel,
                -MAX_CROUCH_ACC,
                MAX_CROUCH_ACC,
            )
        )
        crouch_vel = float(
            np.clip(self._prev_crouch_vel + DT * acc_c, -MAX_CROUCH_VEL, MAX_CROUCH_VEL)
        )
        crouch_raw = self._prev_crouch + DT * crouch_vel
        if (crouch_raw <= 0.0 and crouch_vel < 0.0) or (crouch_raw >= 1.0 and crouch_vel > 0.0):
            crouch_vel = 0.0
        crouch = float(np.clip(crouch_raw, 0.0, 1.0))
        self._prev_crouch = crouch
        self._prev_crouch_vel = crouch_vel
        alpha = MAX_CROUCH * crouch
        torso_drop = 0.215 * alpha + 0.198 * (alpha**2)

        # Coupled 25-DoF Base + Dual-Arm + CoM-Balance WBC
        goal_offset = u[3:9].reshape(2, 3) * HAND_OFFSET
        goal_hands = self.home_hands.astype(np.float64) + goal_offset
        goal_hands[:, 0] = np.maximum(goal_hands[:, 0], 0.22)
        def_y = max(0.0, 0.16 - float(goal_hands[0, 1] - goal_hands[1, 1]))
        goal_hands[0, 1] += 0.5 * def_y
        goal_hands[1, 1] -= 0.5 * def_y
        goal_hands[:, 2] -= torso_drop
        mean_off_x = 0.5 * (goal_offset[0, 0] + goal_offset[1, 0])
        mean_off_y = 0.5 * (goal_offset[0, 1] + goal_offset[1, 1])
        lat = max(0.0, abs(mean_off_y) - 0.04) * (1.0 if mean_off_x > -0.02 else 0.0)
        reach_mag = float(np.hypot(max(0.0, mean_off_x - 0.04), lat))
        assist_gate = min(1.0, reach_mag / 0.08)
        xyz_err = goal_hands - hands[0]
        rpy_err = _rotation_error_np(self.home_rots, rots[0])
        hand_vel = np.concatenate(
            (WBC_PROFILE.xyz_gain * xyz_err, WBC_PROFILE.rotation_gain * rpy_err), axis=-1
        ).reshape(12)
        com_vel = -COM_WBC_GAIN * (com_xyz[:2] - self.home_com)
        task_vel = np.concatenate((hand_vel, com_vel)) * self._weights_ext

        jac_base = np.zeros((12, 3), dtype=np.float64)
        for idx, row_off in enumerate((0, 6)):
            px, py = hands[0, idx, 0], hands[0, idx, 1]
            jac_base[row_off : row_off + 2, :2] = np.eye(2)
            jac_base[row_off, 2] = -py
            jac_base[row_off + 1, 2] = px
            jac_base[row_off + 5, 2] = 1.0
        jac_base *= assist_gate
        jac_com_wb = np.concatenate((np.zeros((2, 3), dtype=np.float64), jac_com[:2]), axis=1)
        jac_wb = np.vstack((np.hstack((jac_base, jac_joints[0])), jac_com_wb))

        weighted = jac_wb * self._weights_ext[:, None]
        transpose = weighted.T * self._freedom_ext[:, None]
        low, high = np.asarray(bounds, dtype=np.float64).T
        pull_j = (transpose @ task_vel)[3:]
        room = np.where(pull_j >= 0.0, high - q_arr, q_arr - low)
        limit_weight = np.clip((room - WBC_PROFILE.position_margin) / 0.055, 0.08, 1.0)
        transpose[3:] *= limit_weight[:, None]

        normal = weighted @ transpose + np.eye(14) * WBC_PROFILE.damping
        sol = np.linalg.solve(normal, task_vel)
        wb_rates = transpose @ sol
        v_null = np.zeros_like(wb_rates)
        v_null[8] = 2.4 * (self.home[5] - q_arr[5])
        v_null[9:23] = 0.25 * (self.home[6:20] - q_arr[6:20])
        null_task = weighted @ v_null
        wb_rates = wb_rates + v_null - transpose @ np.linalg.solve(normal, null_task)

        raw_base = np.clip(u[:3] * BASE_RATE + wb_rates[:3], -BASE_RATE, BASE_RATE)
        jerk = np.clip(
            (OMEGA_BASE**2) * (raw_base - self._prev_base_cmd)
            - 2.0 * OMEGA_BASE * self._prev_base_acc,
            -BASE_JERK.astype(np.float64),
            BASE_JERK.astype(np.float64),
        )
        base_acc = np.clip(
            self._prev_base_acc + DT * jerk,
            -BASE_ACCEL.astype(np.float64),
            BASE_ACCEL.astype(np.float64),
        )
        twist_raw = self._prev_base_cmd + DT * base_acc
        cap_vec = np.minimum(BASE_RATE, np.asarray(base_cap, dtype=np.float64))
        base_acc = np.where(
            ((twist_raw >= cap_vec) & (base_acc > 0.0))
            | ((twist_raw <= -cap_vec) & (base_acc < 0.0)),
            0.0,
            base_acc,
        )
        base = np.clip(twist_raw, -cap_vec, cap_vec)
        self._prev_base_acc = base_acc
        self._prev_base_cmd = base.copy()

        j_rates = wb_rates[3:].copy()
        q_ref_waist = np.array(
            [
                0.0,
                self.home[1] + alpha,
                self.home[2] - 2.0 * alpha,
                self.home[3] + alpha,
                0.0,
            ],
            dtype=np.float64,
        )
        q_ref_head = np.array([0.0, -0.35 * crouch], dtype=np.float64)
        j_rates[:5] = 8.0 * (q_ref_waist - q_arr[:5])
        j_rates[-2:] = 5.0 * (q_ref_head - q_arr[-2:])

        jr = np.asarray(joint_rate, dtype=np.float64)
        ratio = j_rates / jr
        arm_scale = max(1.0, float(np.max(np.abs(ratio[5:20]))))
        ratio[:5] = np.clip(ratio[:5], -1.0, 1.0)
        ratio[5:20] = ratio[5:20] / arm_scale
        ratio[20:] = np.clip(ratio[20:], -1.0, 1.0)

        lead = LEAD_TIME * jr
        raw_q = np.clip(q_arr + lead * np.clip(ratio, -1.0, 1.0), low, high)
        margin = np.minimum(WBC_PROFILE.position_margin, 0.05 * (high - low))
        protected = np.clip(raw_q, low + margin, high - margin)
        raw_q = np.where(np.abs(ratio) > 1e-7, protected, raw_q)
        ema_q = self._prev_q_cmd + JOINT_SMOOTH_ALPHA * (raw_q - self._prev_q_cmd)
        slew_q = DT * jr
        angles = np.clip(ema_q, self._prev_q_cmd - slew_q, self._prev_q_cmd + slew_q)
        angles = np.clip(angles, np.maximum(q_arr - lead, low), np.minimum(q_arr + lead, high))
        self._prev_q_cmd = angles.copy()
        return base, angles
