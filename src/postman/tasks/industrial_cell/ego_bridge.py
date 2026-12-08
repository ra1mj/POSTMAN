"""BFM / HoloMotion / SuperMimic Tri-Anchor Ego Bridge & Bidirectional Telemetry."""

from __future__ import annotations

import json
import math
from typing import Any

import torch

from .kinematics_torch import rpy_to_rotmat

# Canonical URDF Home reference poses matching Luna 680 Tri-Anchor frames:
# - Anchor 1 (Base): tracking_base_link / base_link SE(2)
# - Anchor 2 (Thorax): torso_link in base_link
# - Anchor 3 (Dual EE): left_tool & right_tool in torso_link (Egocentric Thorax frame)
THORAX_HOME_IN_BASE = (0.0481, 0.0, 1.1566)
EE_HOME_IN_THORAX = (
    (0.4098, 0.1807, -0.2287),
    (0.4098, -0.1807, -0.2287),
)

IND_BASE_RATE = (0.46, 0.38, 0.72)
EE_THORAX_OFFSET = (0.36, 0.36, 0.24)
EE_YAW_MAX = 0.65

# Exact actor_obs channel indices predicted by SuperMimic EgoDynamicsHead (18 dims):
# [base_vel_norm(3), thorax_pos_rel(3), ee_pos_th_rel(6), ee_force_th(6)]
EGO_OBS_SLICE_INDICES = (
    44,
    45,
    46,
    51,
    52,
    53,
    57,
    58,
    59,
    60,
    61,
    62,
    67,
    68,
    69,
    70,
    71,
    72,
)

EGO_MODE_NAMES = ("TASK_AUTONOMOUS", "EGO_TELEOP", "SHARED_EGO_MANIP")


def decode_thorax_setpoint(
    u_th: torch.Tensor, home_thorax_pos: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode normalized Thorax command [..., 3] into pose in base_link + angles."""
    u_th_c = u_th.clamp(-1.0, 1.0)
    u_dz, u_pitch, u_yaw = u_th_c[..., 0], u_th_c[..., 1], u_th_c[..., 2]
    dz_th = torch.where(u_dz <= 0.0, 0.30 * u_dz, 0.04 * u_dz)
    pitch_th = torch.where(u_pitch >= 0.0, 0.36 * u_pitch, 0.18 * u_pitch)
    yaw_th = 0.55 * u_yaw

    crouch_drop = (-dz_th).clamp(min=0.0)
    zeros = torch.zeros_like(dz_th)
    pos_b = torch.stack(
        (
            home_thorax_pos[0] + 0.10 * crouch_drop + 0.25 * torch.sin(pitch_th),
            home_thorax_pos[1].expand_as(dz_th),
            home_thorax_pos[2] + dz_th - 0.25 * (1.0 - torch.cos(pitch_th)),
        ),
        dim=-1,
    )
    rot_b = rpy_to_rotmat(torch.stack((zeros, pitch_th, yaw_th), dim=-1))
    return pos_b, rot_b, dz_th, pitch_th, yaw_th


def decode_ee_thorax_setpoints(
    u_ee: torch.Tensor,
    home_ee_th: torch.Tensor,
    *,
    overhead_reach: torch.Tensor | bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode normalized Dual-EE command [..., 8] into positions [..., 2, 3] & yaws [..., 2]."""
    offset = torch.tensor(EE_THORAX_OFFSET, device=u_ee.device, dtype=u_ee.dtype)
    u_c = u_ee.clamp(-1.0, 1.0)
    u_xyz = torch.stack((u_c[..., 0:3], u_c[..., 4:7]), dim=-2)
    u_yaw = torch.stack((u_c[..., 3], u_c[..., 7]), dim=-1)
    pos_th = home_ee_th[None] + u_xyz * offset[None, None]
    if isinstance(overhead_reach, torch.Tensor):
        ov_mask = overhead_reach.to(device=u_ee.device, dtype=u_ee.dtype).reshape(-1, 1)
    else:
        ov_mask = torch.full(
            (u_ee.shape[0], 1), 1.0 if overhead_reach else 0.0, device=u_ee.device, dtype=u_ee.dtype
        )
    # In free-motion ego/language mode (m_task == 0), allow upward arm reach up to +0.86m above HOME
    extra_up = torch.relu(u_xyz[..., 2]) * (0.86 - offset[2]) * ov_mask
    ez_raw = pos_th[..., 2] + extra_up
    ez_max = 0.25 + 0.47 * ov_mask
    ez = torch.minimum(ez_raw.clamp(min=-0.40), ez_max)
    overhead_frac = ((ez - 0.10) / 0.52).clamp(0.0, 1.0) * ov_mask

    ex_min = 0.14 - 0.09 * overhead_frac
    ex = torch.maximum(pos_th[..., 0] - 0.24 * overhead_frac, ex_min)
    ey_l = pos_th[..., 0, 1] + 0.05 * overhead_frac[..., 0]
    ey_r = pos_th[..., 1, 1] - 0.05 * overhead_frac[..., 1]
    sep_y = ey_l - ey_r
    def_y = torch.relu(0.14 - sep_y)
    ey = torch.stack((ey_l + 0.5 * def_y, ey_r - 0.5 * def_y), dim=-1)
    return torch.stack((ex, ey, ez), dim=-1), (u_yaw * EE_YAW_MAX).clamp(-EE_YAW_MAX, EE_YAW_MAX)


def sample_ego_commands(
    count: int,
    *,
    device: str | torch.device = "cpu",
    mode_probs: tuple[float, float, float] = (0.65, 0.20, 0.15),
    stress_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample BFM/HoloMotion masked Tri-Anchor commands [count, 14] and masks [count, 5]."""
    cmd = torch.zeros((count, 14), device=device, dtype=torch.float32)
    mask = torch.zeros((count, 5), device=device, dtype=torch.float32)

    p_task, p_teleop, _p_shared = mode_probs
    r = torch.rand(count, device=device)
    is_task = r < p_task
    is_teleop = (r >= p_task) & (r < p_task + p_teleop)
    is_shared = ~(is_task | is_teleop)

    mask[is_task, 4] = 1.0
    mask[is_shared, 4] = 1.0

    # Shared manipulation: partial human ego cue (either base+thorax or thorax+hands) + task
    n_sh = int(is_shared.sum().item())
    if n_sh > 0:
        sh_idx = is_shared.nonzero(as_tuple=False).squeeze(-1)
        sh_kind = torch.rand(n_sh, device=device)
        sh_base_only = sh_kind < 0.5
        mask[sh_idx[sh_base_only], 0] = 1.0
        cmd[sh_idx[sh_base_only], 0] = torch.empty(
            int(sh_base_only.sum()), device=device
        ).uniform_(0.20, 0.65)
        cmd[sh_idx[sh_base_only], 1:3] = torch.empty(
            (int(sh_base_only.sum()), 2), device=device
        ).uniform_(-0.35, 0.35)

        sh_th_ee = ~sh_base_only
        n_te = int(sh_th_ee.sum())
        if n_te > 0:
            sub = sh_idx[sh_th_ee]
            mask[sub, 1] = 1.0
            mask[sub, 2] = 1.0
            mask[sub, 3] = 1.0
            cmd[sub, 3:6] = torch.empty((n_te, 3), device=device).uniform_(-0.30, 0.30)
            cmd[sub, 6:10] = torch.empty((n_te, 4), device=device).uniform_(-0.35, 0.35)
            cmd[sub, 10:14] = torch.empty((n_te, 4), device=device).uniform_(-0.35, 0.35)

    # Full / Sparse HoloMotion Any-Command Ego Teleop (mask_task == 0)
    n_tel = int(is_teleop.sum().item())
    if n_tel > 0:
        tel_idx = is_teleop.nonzero(as_tuple=False).squeeze(-1)
        sub_mode = torch.rand(n_tel, device=device)
        # 40% all 3 anchors active, 25% thorax + hands, 20% hands-only sparse, 15% base + thorax
        all_3 = sub_mode < 0.40
        th_ee = (sub_mode >= 0.40) & (sub_mode < 0.65)
        ee_only = (sub_mode >= 0.65) & (sub_mode < 0.85)
        base_th = sub_mode >= 0.85

        mask[tel_idx[all_3 | base_th], 0] = 1.0
        mask[tel_idx[all_3 | th_ee | base_th], 1] = 1.0
        mask[tel_idx[all_3 | th_ee | ee_only], 2] = 1.0
        mask[tel_idx[all_3 | th_ee | ee_only], 3] = 1.0

        # Sample smooth feasible workspace targets inside Luna 680 Tri-Anchor envelope
        cmd[tel_idx, 0] = torch.empty(n_tel, device=device).uniform_(-0.30, 0.70)
        cmd[tel_idx, 1] = torch.empty(n_tel, device=device).uniform_(-0.50, 0.50)
        cmd[tel_idx, 2] = torch.empty(n_tel, device=device).uniform_(-0.60, 0.60)

        dz_lo = -0.82
        cmd[tel_idx, 3] = torch.empty(n_tel, device=device).uniform_(dz_lo, 0.15)
        cmd[tel_idx, 4] = torch.empty(n_tel, device=device).uniform_(-0.25, 0.58)
        cmd[tel_idx, 5] = torch.empty(n_tel, device=device).uniform_(-0.65, 0.65)

        for arm_off in (6, 10):
            cmd[tel_idx, arm_off] = torch.empty(n_tel, device=device).uniform_(-0.36, 0.48)
            cmd[tel_idx, arm_off + 1] = torch.empty(n_tel, device=device).uniform_(-0.36, 0.36)
            cmd[tel_idx, arm_off + 2] = torch.empty(n_tel, device=device).uniform_(-0.28, 0.48)
            cmd[tel_idx, arm_off + 3] = torch.empty(n_tel, device=device).uniform_(-0.60, 0.60)

        # Keep masked-out anchor components clean zeros
        m_expand = torch.cat(
            (
                mask[tel_idx, 0:1].expand(-1, 3),
                mask[tel_idx, 1:2].expand(-1, 3),
                mask[tel_idx, 2:3].expand(-1, 4),
                mask[tel_idx, 3:4].expand(-1, 4),
            ),
            dim=-1,
        )
        cmd[tel_idx] = cmd[tel_idx] * m_expand

    return cmd, mask


_PRESETS: dict[str, dict[str, Any]] = {
    "auto_dock": {"mode": "task", "task_active": True},
    "stand_home": {
        "base": [0.0, 0.0, 0.0],
        "thorax": {"dz": 0.0, "pitch": 0.0, "yaw": 0.0},
        "left_ee": {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0},
        "right_ee": {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0},
        "task_active": False,
    },
    "crouch_traverse": {
        "base": [0.34, 0.0, 0.0],
        "thorax": {"dz": -0.26, "pitch": 0.05, "yaw": 0.0},
        "left_ee": {"delta_thorax": [-0.16, -0.04, 0.10], "yaw": 0.0},
        "right_ee": {"delta_thorax": [-0.16, 0.04, 0.10], "yaw": 0.0},
        "task_active": False,
    },
    "thorax_lean_reach": {
        "base": [0.0, 0.0, 0.0],
        "thorax": {"dz": -0.05, "pitch": 0.22, "yaw": 0.25},
        "left_ee": {"delta_thorax": [0.16, -0.05, 0.04], "yaw": 0.18},
        "right_ee": {"delta_thorax": [0.16, 0.05, 0.04], "yaw": 0.18},
        "task_active": False,
    },
    "bimanual_pocket_seat": {
        "base": [0.0, 0.0, 0.0],
        "thorax": {"dz": -0.02, "pitch": 0.08, "yaw": 0.0},
        "left_ee": {"pos_thorax": [0.42, 0.105, -0.265], "yaw": 0.0},
        "right_ee": {"pos_thorax": [0.42, -0.105, -0.265], "yaw": 0.0},
        "task_active": False,
    },
    "twist_inspect_left": {
        "base": [0.0, 0.0, 0.18],
        "thorax": {"dz": -0.04, "pitch": 0.12, "yaw": 0.35},
        "left_ee": {"delta_thorax": [0.10, 0.08, 0.08], "yaw": 0.30},
        "right_ee": {"delta_thorax": [0.05, 0.06, -0.02], "yaw": 0.20},
        "task_active": False,
    },
    "twist_inspect_right": {
        "base": [0.0, 0.0, -0.18],
        "thorax": {"dz": -0.04, "pitch": 0.12, "yaw": -0.35},
        "left_ee": {"delta_thorax": [0.05, -0.06, -0.02], "yaw": -0.20},
        "right_ee": {"delta_thorax": [0.10, -0.08, 0.08], "yaw": -0.30},
        "task_active": False,
    },
}


def _encode_thorax_physical(dz: float, pitch: float, yaw: float) -> tuple[float, float, float]:
    u_dz = dz / 0.30 if dz <= 0.0 else dz / 0.04
    u_pitch = pitch / 0.36 if pitch >= 0.0 else pitch / 0.18
    u_yaw = yaw / 0.55
    return (
        max(-1.0, min(1.0, float(u_dz))),
        max(-1.0, min(1.0, float(u_pitch))),
        max(-1.0, min(1.0, float(u_yaw))),
    )


def _encode_ee_physical(
    entry: dict[str, Any], side_idx: int, morph_scale: float
) -> tuple[float, float, float, float]:
    home = EE_HOME_IN_THORAX[side_idx]
    if "pos_thorax" in entry:
        pos = entry["pos_thorax"]
        dx = float(pos[0]) - home[0]
        dy = float(pos[1]) - home[1]
        dz = float(pos[2]) - home[2]
    elif "pos" in entry:
        pos = entry["pos"]
        # Human chest-to-wrist vector (assuming ~0.41 m nominal rest offset or direct delta)
        raw_x, raw_y, raw_z = float(pos[0]), float(pos[1]), float(pos[2])
        dx = raw_x * morph_scale - home[0]
        dy = raw_y * morph_scale - home[1]
        dz = raw_z * morph_scale - home[2]
    elif "delta_thorax" in entry:
        delta = entry["delta_thorax"]
        dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    else:
        delta = entry.get("delta", [0.0, 0.0, 0.0])
        dx = float(delta[0]) * morph_scale
        dy = float(delta[1]) * morph_scale
        dz = float(delta[2]) * morph_scale
    yaw = float(entry.get("yaw", entry.get("dyaw", 0.0)))
    return (
        max(-1.0, min(1.0, dx / EE_THORAX_OFFSET[0])),
        max(-1.0, min(1.0, dy / EE_THORAX_OFFSET[1])),
        max(-1.0, min(1.0, dz / EE_THORAX_OFFSET[2])),
        max(-1.0, min(1.0, yaw / EE_YAW_MAX)),
    )


def parse_ego_message(
    message: dict[str, Any] | str,
    *,
    num_envs: int = 1,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Parse human ego VR/MoCap, direct Tri-Anchor, or preset messages into [B,14] & [B,5].

    Supported message formats:
    1. Preset: ``{"preset": "crouch_traverse"}`` or ``"thorax_lean_reach"`` (JSON or bare name).
    2. Direct Tri-Anchor (HoloMotion Any-Command):
       ``{"base": [vx, vy, wz], "thorax": {"dz": ..., "pitch": ..., "yaw": ...},
          "left_ee": {"delta_thorax": [...], "yaw": ...}, "right_ee": {...}, "task_active": false}``
       Omitted anchors keep their mask bit ``0.0`` (sparse conditioning).
    3. Raw Human Ego VR / MoCap:
       ``{"human_height_m": 1.75, "pelvis_vel": [vx, vy, wz],
          "chest_pose": {"dz": ..., "pitch": ..., "yaw": ...},
          "left_wrist_in_chest": {"pos": [x, y, z], "yaw": ...},
          "right_wrist_in_chest": {"pos": [x, y, z], "yaw": ...}, "task_active": false}``
       Morphologically scales chest-to-wrist kinematics to Luna 680 proportions.
    """
    if isinstance(message, str):
        stripped = message.strip()
        if stripped in _PRESETS:
            payload = dict(_PRESETS[stripped])
            payload.setdefault("label", stripped)
        else:
            payload = json.loads(stripped)
    else:
        payload = dict(message)

    if "preset" in payload:
        preset_name = str(payload["preset"])
        if preset_name not in _PRESETS:
            raise ValueError(f"Unknown ego preset {preset_name!r}; choose from {sorted(_PRESETS)}")
        merged = dict(_PRESETS[preset_name])
        merged.update({k: v for k, v in payload.items() if k != "preset"})
        merged.setdefault("label", preset_name)
        payload = merged

    cmd_1d = torch.zeros(14, dtype=torch.float32, device=device)
    mask_1d = torch.zeros(5, dtype=torch.float32, device=device)

    task_active = bool(payload.get("task_active", payload.get("mode") == "task"))
    mask_1d[4] = 1.0 if task_active else 0.0

    # Morphological chest->wrist retargeting factor relative to Luna 680 upper limb reach
    morph_scale = 1.0
    if "human_height_m" in payload or "chest_pose" in payload or "left_wrist_in_chest" in payload:
        h_m = max(1.20, min(2.20, float(payload.get("human_height_m", 1.75))))
        morph_scale = 0.58 / (0.34 * h_m)

    base_spec = payload.get("base", payload.get("pelvis_vel"))
    if base_spec is not None:
        if isinstance(base_spec, dict):
            bv = [
                float(base_spec.get("vx", 0.0)),
                float(base_spec.get("vy", 0.0)),
                float(base_spec.get("wz", base_spec.get("omega", 0.0))),
            ]
        else:
            bv = [float(base_spec[0]), float(base_spec[1]), float(base_spec[2])]
        for i in range(3):
            cmd_1d[i] = max(-1.0, min(1.0, bv[i] / IND_BASE_RATE[i]))
        mask_1d[0] = 1.0

    th_spec = payload.get("thorax", payload.get("chest_pose"))
    if th_spec is not None:
        if isinstance(th_spec, dict):
            dz = float(th_spec.get("dz", 0.0))
            pitch = float(th_spec.get("pitch", 0.0))
            yaw = float(th_spec.get("yaw", 0.0))
        else:
            dz, pitch, yaw = float(th_spec[0]), float(th_spec[1]), float(th_spec[2])
        cmd_1d[3], cmd_1d[4], cmd_1d[5] = _encode_thorax_physical(dz * morph_scale, pitch, yaw)
        mask_1d[1] = 1.0

    for side_idx, keys, sl in (
        (0, ("left_ee", "left_wrist_in_chest"), slice(6, 10)),
        (1, ("right_ee", "right_wrist_in_chest"), slice(10, 14)),
    ):
        ee_spec = next((payload[k] for k in keys if k in payload), None)
        if ee_spec is not None:
            if not isinstance(ee_spec, dict):
                yaw_val = ee_spec[3] if len(ee_spec) > 3 else 0.0
                ee_spec = {"delta_thorax": ee_spec[:3], "yaw": yaw_val}
            vals = _encode_ee_physical(ee_spec, side_idx, morph_scale)
            cmd_1d[sl] = torch.tensor(vals, dtype=torch.float32, device=device)
            mask_1d[2 + side_idx] = 1.0

    # If caller sends an empty message without base/thorax/ee, default to task autonomy
    if mask_1d.sum().item() == 0.0:
        mask_1d[4] = 1.0

    cmd = cmd_1d[None].expand(num_envs, -1).contiguous()
    mask = mask_1d[None].expand(num_envs, -1).contiguous()
    summary = {
        "label": str(payload.get("label", "custom_ego")),
        "morph_scale": round(morph_scale, 4),
        "active_anchors": {
            "base": bool(mask_1d[0].item() > 0.5),
            "thorax": bool(mask_1d[1].item() > 0.5),
            "left_ee": bool(mask_1d[2].item() > 0.5),
            "right_ee": bool(mask_1d[3].item() > 0.5),
            "task_active": bool(mask_1d[4].item() > 0.5),
        },
        "cmd_norm": [round(float(x), 4) for x in cmd_1d.tolist()],
    }
    return cmd, mask, summary


def build_ego_feedback(
    env,
    *,
    agent=None,
    actor_obs: torch.Tensor | None = None,
    next_actor_obs: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
    env_id: int = 0,
) -> dict[str, Any]:
    """Build structured human-centric Tri-Anchor & tactile force feedback packet."""
    from .mdp import _compute_snapshot, industrial_actor_obs  # avoid circular import

    snap = _compute_snapshot(env)
    wbc = env.action_manager.get_term("whole_body")
    cmd_anchors = wbc.latest_cmd_anchors
    idx = int(env_id)

    bpose = snap["bpose"][idx]
    bvel_b = snap["bvel_b"][idx]
    th_pos = snap["fk"]["thorax_pos_b"][idx]
    th_rpy = snap["thorax_rpy"][idx]
    ee_pos_th = snap["fk"]["ee_pos_th"][idx]
    ee_yaw_th = snap["ee_yaw_th"][idx]

    th_pos_des = cmd_anchors["thorax_pos_des_b"][idx]
    ee_pos_des_th = cmd_anchors["ee_pos_des_th"][idx]
    ee_yaw_des_th = cmd_anchors["ee_yaw_des_th"][idx]
    adm_b = cmd_anchors["adm_deflection_b"][idx]

    f_l_th = snap["f_on_L_th"][idx]
    f_r_th = snap["f_on_R_th"][idx]
    tau_l_th = snap["tau_on_L_th"][idx]
    tau_r_th = snap["tau_on_R_th"][idx]
    f_l_mag = float(snap["f_on_L_mag"][idx].item())
    f_r_mag = float(snap["f_on_R_mag"][idx].item())

    # Smooth normalized haptic intensity [0..1] saturated around 25 N
    haptic_l = min(1.0, math.tanh(f_l_mag / 18.0))
    haptic_r = min(1.0, math.tanh(f_r_mag / 18.0))

    wm_feedback: dict[str, Any] = {}
    if agent is not None and getattr(agent, "ego_head", None) is not None and actor_obs is not None:
        act_t = action if action is not None else wbc.raw_action
        post_obs = next_actor_obs if next_actor_obs is not None else industrial_actor_obs(env)
        with torch.no_grad():
            pred = agent.predict_ego_dynamics(actor_obs[idx : idx + 1], act_t[idx : idx + 1])[0]
        actual_dyn = post_obs[idx, list(EGO_OBS_SLICE_INDICES)]
        pred_f_l = pred[12:15] * 25.0
        pred_f_r = pred[15:18] * 25.0
        surprise_l = float((pred_f_l - f_l_th).norm().item())
        surprise_r = float((pred_f_r - f_r_th).norm().item())
        wm_feedback = {
            "pred_next_thorax_rel": [round(float(x), 4) for x in pred[3:6].tolist()],
            "pred_next_force_L_th_N": [round(float(x), 2) for x in pred_f_l.tolist()],
            "pred_next_force_R_th_N": [round(float(x), 2) for x in pred_f_r.tolist()],
            "dyn_obs_l1_err": round(float((pred - actual_dyn).abs().mean().item()), 4),
            "contact_surprise_N": round(0.5 * (surprise_l + surprise_r), 2),
        }

    return {
        "sim_time_s": round(float(env.episode_length_buf[idx].item()) * 0.05, 3),
        "anchors_actual": {
            "base_pose_world": [round(float(x), 4) for x in bpose.tolist()],
            "base_vel_body_mps": [round(float(x), 4) for x in bvel_b.tolist()],
            "thorax_pos_in_base_m": [round(float(x), 4) for x in th_pos.tolist()],
            "thorax_rpy_rad": [round(float(x), 4) for x in th_rpy.tolist()],
            "left_ee_in_thorax_m": [round(float(x), 4) for x in ee_pos_th[0].tolist()],
            "right_ee_in_thorax_m": [round(float(x), 4) for x in ee_pos_th[1].tolist()],
            "ee_yaw_in_thorax_rad": [
                round(float(ee_yaw_th[0].item()), 4),
                round(float(ee_yaw_th[1].item()), 4),
            ],
        },
        "anchor_tracking_error": {
            "base_vel_err_mps": round(
                float((bvel_b - cmd_anchors["base_cmd"][idx]).norm().item()), 4
            ),
            "thorax_pos_err_mm": round(float((th_pos - th_pos_des).norm().item() * 1000.0), 2),
            "left_ee_err_mm": round(
                float((ee_pos_th[0] - ee_pos_des_th[0]).norm().item() * 1000.0), 2
            ),
            "right_ee_err_mm": round(
                float((ee_pos_th[1] - ee_pos_des_th[1]).norm().item() * 1000.0), 2
            ),
            "ee_yaw_err_deg": round(
                float(math.degrees((ee_yaw_th - ee_yaw_des_th).abs().mean().item())), 2
            ),
        },
        "tactile_contact_ego": {
            "left_force_thorax_N": [round(float(x), 2) for x in f_l_th.tolist()],
            "right_force_thorax_N": [round(float(x), 2) for x in f_r_th.tolist()],
            "left_torque_thorax_Nm": [round(float(x), 3) for x in tau_l_th.tolist()],
            "right_torque_thorax_Nm": [round(float(x), 3) for x in tau_r_th.tolist()],
            "left_force_norm_N": round(f_l_mag, 2),
            "right_force_norm_N": round(f_r_mag, 2),
            "haptic_intensity": [round(haptic_l, 3), round(haptic_r, 3)],
            "admittance_yield_mm": [
                round(float(adm_b[0].norm().item() * 1000.0), 2),
                round(float(adm_b[1].norm().item() * 1000.0), 2),
            ],
        },
        "tote_state": {
            "pos_err_mm": round(float(snap["tote_pos_err"][idx].item() * 1000.0), 2),
            "yaw_err_deg": round(float(math.degrees(snap["tote_yaw_err"][idx].item())), 2),
            "tilt_deg": round(float(math.degrees(snap["tote_tilt_rad"][idx].item())), 2),
            "table_normal_N": round(float(snap["tote_table_fz"][idx].item()), 2),
            "both_seated": bool(snap["both_seated"][idx].item()),
            "docked": bool(snap["docked"][idx].item()),
        },
        "safety_clearance": {
            "min_bollard_clear_cm": round(
                float(snap["min_bollard_clear"][idx].item() * 100.0), 2
            ),
            "gantry_clear_cm": round(float(snap["gantry_clear_z"][idx].item() * 100.0), 2),
            "collided": bool(snap["collided"][idx].item()),
            "min_self_clearance_mm": round(float(snap["min_self_clear"][idx].item() * 1000.0), 2),
            "self_cbf_active": bool(snap["cbf_active"][idx].item()),
            "self_shield_triggered": bool(snap["shield_triggered"][idx].item()),
        },
        "trajectory_smoothness": {
            "action_rate_rms": round(
                math.sqrt(max(0.0, float(snap["act_rate_sq"][idx].item()))), 4
            ),
            "action_jerk_rms": round(
                math.sqrt(max(0.0, float(snap["act_jerk_sq"][idx].item()))), 4
            ),
            "joint_acc_rms_rad_s2": round(
                math.sqrt(max(0.0, float(snap["joint_acc_sq"][idx].item()))), 3
            ),
            "joint_jerk_rms_rad_s3": round(
                math.sqrt(max(0.0, float(snap["joint_jerk_sq"][idx].item()))), 2
            ),
        },
        "world_model_feedback": wm_feedback,
    }
