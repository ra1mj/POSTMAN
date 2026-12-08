"""Pure-PyTorch batched Tri-Anchor kinematics, Jacobians, and CoM for Gento Luna V3 680."""

from __future__ import annotations

import torch

from postman.asset_zoo.robots.luna_680 import (
    HEAD_COL_OFFSET,
    LUNA_BASE_ANCHOR_BODY,
    LUNA_EE_ANCHOR_BODIES,
    LUNA_THORAX_ANCHOR_BODY,
)
from postman.luna.model import HANDS, JOINTS, LunaModel, default_urdf


def quat_to_rotmat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion(s) [..., 4] (w, x, y, z) to rotation matrix [..., 3, 3]."""
    q = quat_wxyz / quat_wxyz.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def _quat_to_rotmat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    return quat_to_rotmat(quat_wxyz)


def rpy_to_rotmat(rpy: torch.Tensor) -> torch.Tensor:
    """Convert ZYX Euler angles [..., 3] (roll, pitch, yaw) to rotation matrix [..., 3, 3]."""
    roll, pitch, yaw = rpy.unbind(-1)
    sr, sp, sy = torch.sin(roll), torch.sin(pitch), torch.sin(yaw)
    cr, cp, cy = torch.cos(roll), torch.cos(pitch), torch.cos(yaw)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def rotmat_to_rpy(rot: torch.Tensor) -> torch.Tensor:
    """Extract ZYX Euler angles [..., 3] (roll, pitch, yaw) from rotation matrix [..., 3, 3]."""
    roll = torch.atan2(rot[..., 2, 1], rot[..., 2, 2])
    pitch = torch.asin((-rot[..., 2, 0]).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    return torch.stack((roll, pitch, yaw), dim=-1)


def quat_wxyz_to_rpy(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion(s) [..., 4] (w, x, y, z) to ZYX Euler [..., 3]."""
    return rotmat_to_rpy(quat_to_rotmat(quat_wxyz))


def _axis_angle_rot(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation matrices [B, 3, 3] for fixed local unit axis [3] and angles [B]."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    one_c = 1.0 - c
    ux, uy, uz = axis[0], axis[1], axis[2]
    r00 = c + ux * ux * one_c
    r01 = ux * uy * one_c - uz * s
    r02 = ux * uz * one_c + uy * s
    r10 = uy * ux * one_c + uz * s
    r11 = c + uy * uy * one_c
    r12 = uy * uz * one_c - ux * s
    r20 = uz * ux * one_c - uy * s
    r21 = uz * uy * one_c + ux * s
    r22 = c + uz * uz * one_c
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


class BatchedLunaKinematics:
    """Exact vectorised Tri-Anchor FK, Jacobians, and subtree CoMs in base_link frame."""

    def __init__(self, device: str | torch.device, dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        luna = LunaModel(default_urdf(), meshes=False)
        mm = luna.model

        self.nbody = int(mm.nbody)
        self.base_body = int(luna.base_body)
        self.bounds = torch.as_tensor(luna.bounds, device=self.device, dtype=dtype)
        self.chain = torch.as_tensor(luna.chain, device=self.device, dtype=dtype)[None, :, :, None]
        self.thorax_chain = torch.tensor(
            [1.0 if i < 6 else 0.0 for i in range(len(JOINTS))],
            device=self.device,
            dtype=dtype,
        )[None, :, None]

        # Body tree starting from base_link (id=1). Bodies 2..52 sit in topological order.
        self.parent_ids = [int(mm.body_parentid[b]) for b in range(self.nbody)]
        self.body_pos = torch.as_tensor(mm.body_pos, device=self.device, dtype=dtype)
        self.body_rot = quat_to_rotmat(
            torch.as_tensor(mm.body_quat, device=self.device, dtype=dtype)
        )
        self.body_ipos = torch.as_tensor(mm.body_ipos, device=self.device, dtype=dtype)
        self.body_mass = torch.as_tensor(mm.body_mass, device=self.device, dtype=dtype)
        self.total_mass = float(mm.body_subtreemass[self.base_body])
        self.sub_mass_ratio = torch.as_tensor(
            mm.body_subtreemass[[mm.jnt_bodyid[mm.joint(name).id] for name in JOINTS]]
            / max(self.total_mass, 1e-6),
            device=self.device,
            dtype=dtype,
        )

        self.joint_q_col = [-1] * self.nbody
        self.joint_axes_local: dict[int, torch.Tensor] = {}
        self.joint_body_ids: list[int] = []
        for col, name in enumerate(JOINTS):
            jid = int(mm.joint(name).id)
            bid = int(mm.jnt_bodyid[jid])
            self.joint_q_col[bid] = col
            self.joint_axes_local[bid] = torch.as_tensor(
                mm.jnt_axis[jid], device=self.device, dtype=dtype
            )
            self.joint_body_ids.append(bid)

        self.hand_body_ids = [int(mm.body(name).id) for name in HANDS]
        self.ee_body_ids = [int(mm.body(name).id) for name in LUNA_EE_ANCHOR_BODIES]
        self.thorax_body_id = int(mm.body(LUNA_THORAX_ANCHOR_BODY).id)
        self.tracking_base_id = int(mm.body(LUNA_BASE_ANCHOR_BODY).id)
        self.eyes_body_id = int(mm.body("eyes_link").id)
        self.head_body_id = int(mm.body("Head_J2_Link").id)
        self.head_offset = torch.tensor(HEAD_COL_OFFSET, device=self.device, dtype=dtype)

        # Precompute kinematic ancestor mask [nbody, 22]: 1 if joint col is an ancestor of body bid
        anc = torch.zeros((self.nbody, len(JOINTS)), device=self.device, dtype=dtype)
        for bid in range(self.base_body, self.nbody):
            cur = bid
            while cur >= self.base_body:
                col = self.joint_q_col[cur]
                if col >= 0:
                    anc[bid, col] = 1.0
                if cur == self.base_body:
                    break
                cur = self.parent_ids[cur]
        self.ancestor_mask = anc
        self._hand_ids_t = torch.tensor(self.hand_body_ids, device=self.device, dtype=torch.long)
        self._ee_ids_t = torch.tensor(self.ee_body_ids, device=self.device, dtype=torch.long)
        self._joint_bid_t = torch.tensor(self.joint_body_ids, device=self.device, dtype=torch.long)

        # Optional single-launch NVIDIA Warp GPU kernel backend (~100x faster FK on CUDA)
        self._warp = None
        try:
            from .gpu_kernels import WarpKinematicsAccelerator, warp_available_for

            if warp_available_for(self.device) and dtype == torch.float32:
                self._warp = WarpKinematicsAccelerator(self)
        except Exception:
            self._warp = None

    def forward_bodies_only(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast body positions & rotations [B, N, 3], [B, N, 3, 3] (skips CoM/Tri-Anchor)."""
        if self._warp is not None and q.is_cuda and not q.requires_grad:
            return self._warp.forward_bodies_only(q)
        fk = self.forward(q, include_bodies=True)
        return fk["body_pos_all"], fk["body_rot_all"]

    def forward(
        self, q: torch.Tensor, *, include_bodies: bool = False
    ) -> dict[str, torch.Tensor]:
        """Compute batched FK, Tri-Anchor poses/rotations, head collider, and CoMs."""
        if self._warp is not None and q.is_cuda and not q.requires_grad:
            buf = self._warp.forward_full(q)
            pos_all = buf["pos"]
            rot_all = buf["rot"]
            hands_body = pos_all[:, self._hand_ids_t]
            rots_body = rot_all[:, self._hand_ids_t]
            ee_pos_b = pos_all[:, self._ee_ids_t]
            ee_rot_b = rot_all[:, self._ee_ids_t]
            thorax_pos_b = pos_all[:, self.thorax_body_id]
            thorax_rot_b = rot_all[:, self.thorax_body_id]
            ee_pos_th = torch.bmm(ee_pos_b - thorax_pos_b[:, None, :], thorax_rot_b)
            ee_rot_th = thorax_rot_b.transpose(-1, -2)[:, None] @ ee_rot_b
            eyes_pos_b = pos_all[:, self.eyes_body_id]
            eyes_rot_b = rot_all[:, self.eyes_body_id]
            head_pos = pos_all[:, self.head_body_id]
            head_rot = rot_all[:, self.head_body_id]
            head_col_body = head_pos + (head_rot @ self.head_offset)
            sub_mpos = buf["sub_mpos"]
            sub_mass = buf["sub_mass"].clamp(min=1e-6)
            com_body_xy = (
                sub_mpos[:, self.base_body, :2]
                / sub_mass[:, self.base_body : self.base_body + 1]
            )
            sub_com_body = (
                sub_mpos[:, self._joint_bid_t] / sub_mass[:, self._joint_bid_t].unsqueeze(-1)
            )
            out = {
                "hands_body": hands_body,
                "rots_body": rots_body,
                "ee_pos_b": ee_pos_b,
                "ee_rot_b": ee_rot_b,
                "thorax_pos_b": thorax_pos_b,
                "thorax_rot_b": thorax_rot_b,
                "ee_pos_th": ee_pos_th,
                "ee_rot_th": ee_rot_th,
                "eyes_pos_b": eyes_pos_b,
                "eyes_rot_b": eyes_rot_b,
                "axes_body": buf["axes"],
                "anchors_body": buf["anchors"],
                "com_body_xy": com_body_xy,
                "sub_com_body": sub_com_body,
                "head_col_body": head_col_body,
            }
            if include_bodies:
                out["body_pos_all"] = pos_all
                out["body_rot_all"] = rot_all
            return out
        bsz = q.shape[0]
        pos_list: list[torch.Tensor | None] = [None] * self.nbody
        rot_list: list[torch.Tensor | None] = [None] * self.nbody

        eye3 = torch.eye(3, device=q.device, dtype=q.dtype).expand(bsz, 3, 3)
        zero3 = torch.zeros((bsz, 3), device=q.device, dtype=q.dtype)
        pos_list[self.base_body] = zero3
        rot_list[self.base_body] = eye3

        axes_by_body: dict[int, torch.Tensor] = {}
        for bid in range(self.base_body + 1, self.nbody):
            pid = self.parent_ids[bid]
            p_pos = pos_list[pid]
            p_rot = rot_list[pid]
            assert p_pos is not None and p_rot is not None
            b_pos = p_pos + (p_rot @ self.body_pos[bid])
            b_rot = p_rot @ self.body_rot[bid]
            col = self.joint_q_col[bid]
            if col >= 0:
                axis_local = self.joint_axes_local[bid]
                axes_by_body[bid] = b_rot @ axis_local
                b_rot = b_rot @ _axis_angle_rot(axis_local, q[:, col])
            pos_list[bid] = b_pos
            rot_list[bid] = b_rot

        hands_body = torch.stack([pos_list[bid] for bid in self.hand_body_ids], dim=1)  # [B, 2, 3]
        rots_body = torch.stack(
            [rot_list[bid] for bid in self.hand_body_ids], dim=1
        )  # [B, 2, 3, 3]
        ee_pos_b = torch.stack([pos_list[bid] for bid in self.ee_body_ids], dim=1)  # [B, 2, 3]
        ee_rot_b = torch.stack([rot_list[bid] for bid in self.ee_body_ids], dim=1)  # [B, 2, 3, 3]

        thorax_pos_b = pos_list[self.thorax_body_id]
        thorax_rot_b = rot_list[self.thorax_body_id]
        assert thorax_pos_b is not None and thorax_rot_b is not None
        ee_pos_th = torch.bmm(ee_pos_b - thorax_pos_b[:, None, :], thorax_rot_b)
        ee_rot_th = thorax_rot_b.transpose(-1, -2)[:, None] @ ee_rot_b

        eyes_pos_b = pos_list[self.eyes_body_id]
        eyes_rot_b = rot_list[self.eyes_body_id]
        assert eyes_pos_b is not None and eyes_rot_b is not None

        axes_body = torch.stack(
            [axes_by_body[bid] for bid in self.joint_body_ids], dim=1
        )  # [B, 22, 3]
        anchors_body = torch.stack(
            [pos_list[bid] for bid in self.joint_body_ids], dim=1
        )  # [B, 22, 3]

        head_pos = pos_list[self.head_body_id]
        head_rot = rot_list[self.head_body_id]
        assert head_pos is not None and head_rot is not None
        head_col_body = head_pos + (head_rot @ self.head_offset)

        # Bottom-up subtree weighted CoM accumulation (exact match to mj_jacSubtreeCom)
        sub_mpos = [zero3.clone() for _ in range(self.nbody)]
        sub_mass = [0.0] * self.nbody
        for bid in range(self.nbody - 1, self.base_body - 1, -1):
            b_pos = pos_list[bid]
            b_rot = rot_list[bid]
            assert b_pos is not None and b_rot is not None
            m_b = float(self.body_mass[bid])
            if m_b > 0.0:
                com_b = b_pos + (b_rot @ self.body_ipos[bid])
                sub_mpos[bid] = sub_mpos[bid] + m_b * com_b
                sub_mass[bid] += m_b
            if bid > self.base_body:
                pid = self.parent_ids[bid]
                sub_mpos[pid] = sub_mpos[pid] + sub_mpos[bid]
                sub_mass[pid] += sub_mass[bid]

        com_body_xy = sub_mpos[self.base_body][:, :2] / max(sub_mass[self.base_body], 1e-6)
        sub_com_body = torch.stack(
            [sub_mpos[bid] / max(sub_mass[bid], 1e-6) for bid in self.joint_body_ids],
            dim=1,
        )
        out = {
            "hands_body": hands_body,
            "rots_body": rots_body,
            "ee_pos_b": ee_pos_b,
            "ee_rot_b": ee_rot_b,
            "thorax_pos_b": thorax_pos_b,
            "thorax_rot_b": thorax_rot_b,
            "ee_pos_th": ee_pos_th,
            "ee_rot_th": ee_rot_th,
            "eyes_pos_b": eyes_pos_b,
            "eyes_rot_b": eyes_rot_b,
            "axes_body": axes_body,
            "anchors_body": anchors_body,
            "com_body_xy": com_body_xy,
            "sub_com_body": sub_com_body,
            "head_col_body": head_col_body,
        }
        if include_bodies:
            out["body_pos_all"] = torch.stack(
                [zero3 if p is None else p for p in pos_list], dim=1
            )
            out["body_rot_all"] = torch.stack(
                [eye3 if r is None else r for r in rot_list], dim=1
            )
        return out
