"""Pure-PyTorch batched kinematics, Jacobians, and CoM for Gento Luna V3 680."""

from __future__ import annotations

import torch

from postman.asset_zoo.robots.luna_680 import HEAD_COL_OFFSET
from postman.luna.model import HANDS, JOINTS, LunaModel, default_urdf


def _quat_to_rotmat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion(s) [..., 4] (w, x, y, z) to rotation matrix [..., 3, 3]."""
    w, x, y, z = quat_wxyz.unbind(-1)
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
    """Exact vectorised FK, Jacobians, and subtree CoMs in base_link frame."""

    def __init__(self, device: str | torch.device, dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        luna = LunaModel(default_urdf(), meshes=False)
        mm = luna.model

        self.nbody = int(mm.nbody)
        self.base_body = int(luna.base_body)
        self.bounds = torch.as_tensor(luna.bounds, device=self.device, dtype=dtype)
        self.chain = torch.as_tensor(luna.chain, device=self.device, dtype=dtype)[None, :, :, None]

        # Body tree starting from base_link (id=1). Bodies 2..52 sit cleanly in topological order.
        self.parent_ids = [int(mm.body_parentid[b]) for b in range(self.nbody)]
        body_pos = torch.as_tensor(mm.body_pos, device=self.device, dtype=dtype)
        body_quat = torch.as_tensor(mm.body_quat, device=self.device, dtype=dtype)
        body_rot = _quat_to_rotmat(body_quat)
        self.body_pos = body_pos
        self.body_rot = body_rot
        self.body_ipos = torch.as_tensor(mm.body_ipos, device=self.device, dtype=dtype)
        self.body_mass = torch.as_tensor(mm.body_mass, device=self.device, dtype=dtype)
        self.total_mass = float(mm.body_subtreemass[self.base_body])
        self.sub_mass_ratio = torch.as_tensor(
            mm.body_subtreemass[[mm.jnt_bodyid[mm.joint(name).id] for name in JOINTS]]
            / max(self.total_mass, 1e-6),
            device=self.device,
            dtype=dtype,
        )

        # Map each joint in canonical JOINTS order to its child body index and local unit axis.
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
        self.head_body_id = int(mm.body("Head_J2_Link").id)
        self.head_offset = torch.tensor(HEAD_COL_OFFSET, device=self.device, dtype=dtype)

        # Static rigid subtrees directly on base_link (wheels/lidars/IMUs) can be summed once.
        luna_data_zero_com = luna.center_of_mass(luna.bounds.mean(axis=1) * 0.0)
        del luna_data_zero_com
        # Keep full body traversal 2..52 for zero approximation error vs mj_kinematics + mj_comPos.
        self._fixed_base_mass = self.body_mass[self.base_body]
        self._fixed_base_mpos = self.body_mass[self.base_body] * self.body_ipos[self.base_body]

    def forward(self, q: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute batched FK, joint axes/anchors, hand poses, head collider, and CoMs."""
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
        return {
            "hands_body": hands_body,
            "rots_body": rots_body,
            "axes_body": axes_body,
            "anchors_body": anchors_body,
            "com_body_xy": com_body_xy,
            "sub_com_body": sub_com_body,
            "head_col_body": head_col_body,
        }
