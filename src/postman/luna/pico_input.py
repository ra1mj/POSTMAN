"""Map PICO WebXR grip poses to bounded Luna operator setpoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .control import HEAD_OFFSET, POSITION_OFFSET, ROTATION_OFFSET
from .dds import vector
from .model import BASE_RATE

PICO_TIMEOUT = .24


@dataclass(frozen=True)
class PicoCommand:
    values: np.ndarray
    enabled: bool
    reanchor: bool
    status: str


def quaternion_matrix(raw):
    quaternion = vector(raw, 4, "XR quaternion")
    norm = np.linalg.norm(quaternion)
    if not .85 <= norm <= 1.15:
        raise ValueError("invalid XR quaternion norm")
    x, y, z, w = quaternion / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def heading_frame(view_rotation):
    forward = -view_rotation[:, 2].copy()
    forward[1] = 0.
    magnitude = np.linalg.norm(forward)
    if magnitude < .2:
        raise ValueError("look horizontally before gripping to calibrate forward")
    forward /= magnitude
    up = np.array([0., 1., 0.])
    return np.stack((forward, np.cross(up, forward), up))


def robot_euler(rotation):
    """ZYX Euler angles matching control.rotation_xyz."""
    return np.array([np.arctan2(rotation[2, 1], rotation[2, 2]),
                     np.arcsin(np.clip(-rotation[2, 0], -1., 1.)),
                     np.arctan2(rotation[1, 0], rotation[0, 0])])


def _pitch(rotation):
    return np.arcsin(np.clip(-rotation[1, 2], -1., 1.))


def _switch_axes(sticks):
    normalized = np.maximum((np.abs(sticks) - .20) / .80, 0.) * np.sign(sticks)
    x, y, turn = normalized.clip(-1., 1.)
    return .60 * BASE_RATE * np.array([-y, -x, -turn])


class PicoInput:
    """A dual-grip clutch with pose anchors and a fail-closed tracking watchdog."""

    def __init__(self, headset: str = "PICO"):
        self.headset = headset
        self.frame = None
        self.armed = False
        self.active = False
        self.last_at = None

    def reset(self, status: str | None = None) -> PicoCommand:
        self.frame = None
        self.armed = False
        self.active = False
        self.last_at = None
        return PicoCommand(np.zeros(17), False, False, status or f"等待 {self.headset} 双手柄")

    def update(self, packet: dict, now: float) -> PicoCommand:
        if packet.get("tracked") is False:
            return self.reset("追踪中断 · 请松开双握把")
        if packet.get("tracked") is not True:
            raise ValueError("XR packet missing tracking state")
        grips = packet["grips"]
        if (not isinstance(grips, list) or len(grips) != 2
                or not all(type(state) is bool for state in grips)):
            raise ValueError("expected left and right squeeze states")
        if not any(grips):
            result = self.reset("就绪 · 双手按住握把")
            self.armed = True
            return result
        if not all(grips):
            if self.active:
                return self.reset("已松手 · 松开双握把可重新启用")
            return PicoCommand(np.zeros(17), False, False, "等待双手同时按住")
        expired = self.last_at is not None and now >= self.last_at + PICO_TIMEOUT
        if not self.armed or expired:
            return self.reset("请松开双握把再启用")

        positions = np.stack([vector(packet[key]["p"], 3, key) for key in ("left", "right")])
        if np.max(np.abs(positions)) > 15.:
            raise ValueError("XR pose outside tracking coordinates")
        rotations = [quaternion_matrix(packet[key]["q"]) for key in ("left", "right")]
        viewer = quaternion_matrix(packet["view"])
        sticks = vector(packet["sticks"], 3, "XR sticks")
        valid_options = all(type(packet[key]) is bool for key in ("base", "head"))
        if np.any(np.abs(sticks) > 1.) or not valid_options:
            raise ValueError("invalid XR sticks or options")

        if self.frame is None:
            if np.max(np.abs(sticks)) > .22:
                return self.reset("摇杆归中并松开双握把")
            self.frame = heading_frame(viewer)
            self.anchor_positions = positions
            self.anchor_rotations = rotations
            self.head_pitch = _pitch(viewer)
            self.last_positions, self.last_rotations = positions, rotations
            self.last_at = now
            self.active = True
            return PicoCommand(np.zeros(17), True, True, "已抓握 · 对齐当前姿态")

        if (np.linalg.norm(positions - self.last_positions, axis=1).max() > .24
                or any(np.trace(now_r @ prev_r.T) < 1.6
                       for now_r, prev_r in zip(rotations, self.last_rotations))):
            return self.reset("手柄位姿跃变 · 请松开双握把")

        self.last_at = now
        self.last_positions, self.last_rotations = positions, rotations
        values = np.zeros(17)
        for side in range(2):
            begin = 6 * side
            delta = self.frame @ (positions[side] - self.anchor_positions[side])
            values[begin:begin + 3] = np.clip(delta, -POSITION_OFFSET, POSITION_OFFSET)
            relative = rotations[side] @ self.anchor_rotations[side].T
            robot_rotation = self.frame @ relative @ self.frame.T
            values[begin + 3:begin + 6] = np.clip(robot_euler(robot_rotation),
                                                   -ROTATION_OFFSET, ROTATION_OFFSET)
        if packet["base"]:
            values[12:15] = _switch_axes(sticks)
        if packet["head"]:
            look = -self.frame @ viewer[:, 2]
            values[15:] = np.clip([np.arctan2(look[1], look[0]), _pitch(viewer) - self.head_pitch],
                                  -HEAD_OFFSET, HEAD_OFFSET)
        return PicoCommand(values, True, False, f"{self.headset} 双手追踪")
